/**
 * @file pso_workers.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Particle swarm optimization on several processes that share one swarm in memory.
 *
 * Used for Python objectives. A Python interpreter runs on one core at a time, so using several
 * cores requires several processes ("workers"), each with its own interpreter.
 *
 * Roles:
 *  - The main program allocates the shared memory (memory_size), fills it (prepare_run), starts the
 *    workers and reads the result (collect_run). See gfo/workers.py.
 *  - Every worker process calls run_worker, which runs the optimization loop:
 *
 *      for every iteration:
 *          while there are particles left:
 *              take the next group of particles
 *              learn                               (only learning methods with uses_trials)
 *              move them                           (on threads_per_worker threads)
 *              evaluate them in one call
 *              update their personal bests
 *          wait for the other workers              (the last one to arrive updates the global best
 *                                                   and the inertia weights)
 *
 * A group is a range of consecutive particles. Its size is 1 for objectives that take one point per
 * call. Groups are handed out by a shared counter, so faster workers take more of them.
 *
 * Learning methods in which particles read each other's personal bests
 * (LearningState::reads_other_bests) need all personal bests to stay unchanged while particles
 * move. In that case the workers only store the objective values, and the last worker to arrive
 * updates the personal bests of all particles.
 *
 * Results are identical to a run on one core. The workers use the same functions as pso.hpp, a
 * particle only modifies its own data, the global best stays fixed within an iteration, and random
 * numbers depend only on (seed, iteration, particle). It therefore does not matter which worker
 * handles which particle.
 *
 * Synchronization: workers only communicate through atomic variables in SharedRun. A worker without
 * particles left increments `arrived` and waits for `finished` to change. The last worker to arrive
 * completes the iteration and then increments `finished`. This write uses memory order release and
 * the waiting workers read it with acquire, which guarantees that they also see all data written
 * before it.
 *
 * Layout of the shared memory (number of elements in brackets):
 *      SharedRun
 *      WorkerBest        (workers)
 *      swarm             (GBSwarmTopology::memory_size)
 *      inertia weights   (InertiaState::memory_size)
 *      learning          (LearningState::memory_size)
 *      values            (nparticles, only with reads_other_bests)
 *      intervals         (workers x BestIntervals::memory_size, only with uses_intervals)
 *      lo                (ndims)
 *      hi                (ndims)
 *      loss history      (iterations)
 * SharedRun and WorkerBest fill whole cache lines, so the swarm starts on a new one.
 *
 * @version 0.1
 * @date 2026-12-15
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once
#include <atomic>
#include <chrono>
#include <cstddef>
#include <new>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include "pso.hpp"
#include "pso_workers_constants.hpp"
#include "short_sleep.hpp"

namespace pso_workers {


/**
 * @brief Header of the shared memory: the settings of the run and the synchronization variables.
 */
struct SharedRun {
    //Written by the main program before the workers start, only read after that.
    size_t nparticles;
    size_t ndims;
    size_t group_size;  //Number of particles a worker takes at once.
    int iterations;
    int workers;             //Number of worker processes.
    int threads_per_worker;  //Threads that move the particles of a group, in every worker.
    InertiaParameters inertia_parameters;
    LearningParameters learning_parameters;
    double acceleration1;
    double acceleration2;
    double max_velocity_rate;
    unsigned long long seed;
    pso_detail::Clock::time_point started;  //Start of the run, to measure its duration.

    //Synchronization variables, modified by all workers during the run. They are atomic, so
    //simultaneous changes by several processes are not lost. Each has its own cache line to avoid
    //false sharing (see CACHE_LINE_BYTES).

    //Number of workers that have joined the run. Gives each worker its index.
    alignas(CACHE_LINE_BYTES) std::atomic<int> joined;
    //Index of the next particle that no worker has taken yet in this iteration.
    alignas(CACHE_LINE_BYTES) std::atomic<size_t> next_particle;
    //Number of workers that have finished their part of this iteration.
    alignas(CACHE_LINE_BYTES) std::atomic<int> arrived;
    //Number of completed iterations.
    alignas(CACHE_LINE_BYTES) std::atomic<int> finished;
    alignas(CACHE_LINE_BYTES) std::atomic<int> aborted;  //1: stop as soon as possible.
    //Evaluations in the learn steps of all iterations. Updated by the last worker to arrive.
    long long trials;
};

/**
 * @brief Let this process reuse freed memory instead of returning it to the operating system. Only
 * has an effect on Linux (glibc).
 *
 * Vectorized numpy objectives allocate large temporary arrays in every call. By default glibc
 * returns such memory immediately and requests it again for the next call, which can take longer
 * than the calculation itself. The process keeps its peak memory usage in return, so this is only
 * used in worker processes.
 */
inline void keep_freed_memory(){
#ifdef __GLIBC__
    mallopt(M_MMAP_MAX, 0);         //Allocate large arrays on the heap instead of separately.
    mallopt(M_TRIM_THRESHOLD, -1);  //Never shrink the heap.
#endif
}

//Atomics that use a lock internally would not work between processes.
static_assert(std::atomic<size_t>::is_always_lock_free && std::atomic<int>::is_always_lock_free);


/**
 * @brief Result of one worker for one iteration, used to update the global best.
 */
struct alignas(CACHE_LINE_BYTES) WorkerBest {
    double value;         //Best improved personal best among its particles, or +infinity.
    size_t particle_idx;  //Particle with this value.
    size_t successes;     //Number of improved particles, if the inertia method uses it.
    size_t trials;        //Number of evaluations in the learn step.
};


/**
 * @brief Number of doubles needed for the shared objective values. 0 if the learning method does
 * not need them.
 */
inline size_t count_values(const LearningParameters& learning_parameters, size_t nparticles){
    return get_learning_info(learning_parameters.method).reads_other_bests
        ? round_to_cache_line(nparticles)
        : 0;
}


/**
 * @brief Number of doubles needed for the intervals of the personal bests, one object per worker. 0
 * if the learning method does not use them.
 */
inline size_t count_intervals(
    const LearningParameters& learning_parameters,
    size_t ndims,
    int workers
){
    return get_learning_info(learning_parameters.method).uses_intervals
        ? static_cast<size_t>(std::max(workers, 0)) * BestIntervals::memory_size(ndims)
        : 0;
}


/**
 * @brief Pointers to the parts of the shared memory that follow SharedRun.
 *
 * The parts are stored one after another, in the order of the members. Every process maps the
 * memory to different addresses, so each one calculates its own pointers.
 */
struct SharedArrays {
    WorkerBest* worker_bests;  //One element per worker.
    double* swarm;             //Block of the swarm, see GBSwarmTopology.
    double* inertia_memory;    //Block of the inertia weights, see InertiaState.
    double* learning_memory;   //Block of the learning method, see LearningState. Can be empty.
    double* values;            //Objective value of every particle. Can be empty, see count_values.
    double* intervals_memory;  //Intervals of every worker. Can be empty, see count_intervals.
    double* lo;                //Lower bounds, one per dimension.
    double* hi;                //Upper bounds, one per dimension.
    double* loss_history;      //Best value found so far, one per iteration.

    SharedArrays(
        std::byte* memory,
        size_t nparticles,
        size_t ndims,
        int iterations,
        int workers,
        const InertiaParameters& inertia_parameters,
        const LearningParameters& learning_parameters
    ){

        //The shared memory consists of plain bytes. reinterpret_cast gives them a type, and pointer
        //arithmetic then counts in elements of that type.
        worker_bests = reinterpret_cast<WorkerBest*>(memory + sizeof(SharedRun));

        //Skip one WorkerBest per worker. Everything after them consists of doubles.
        swarm = reinterpret_cast<double*>(worker_bests + workers);
        inertia_memory = swarm + GBSwarmTopology::memory_size(nparticles, ndims);
        learning_memory =
            inertia_memory + InertiaState::memory_size(inertia_parameters, nparticles, iterations);
        values =
            learning_memory + LearningState::memory_size(learning_parameters, nparticles, ndims);
        intervals_memory = values + count_values(learning_parameters, nparticles);
        lo = intervals_memory + count_intervals(learning_parameters, ndims, workers);
        hi = lo + ndims;
        loss_history = hi + ndims;
    }
};


/**
 * @brief The header at the start of the shared memory.
 */
inline SharedRun& get_run(std::byte* memory){
    return *std::launder(reinterpret_cast<SharedRun*>(memory));
}

/**
 * @brief Tell all workers to stop. They react before their next group or while waiting for others,
 * but not during a call of the objective.
 */
inline void abort_run(std::byte* memory){
    get_run(memory).aborted.store(1);
}

/**
 * @brief Pointers to the parts of the shared memory of a prepared run.
 */
inline SharedArrays get_arrays(std::byte* memory){
    const SharedRun& run {get_run(memory)};
    return SharedArrays(
        memory,
        run.nparticles,
        run.ndims,
        run.iterations,
        run.workers,
        run.inertia_parameters,
        run.learning_parameters
    );
}

/**
 * @brief Number of bytes of shared memory needed by a run.
 */
inline size_t memory_size(
    const PSOSettings& settings,
    size_t ndims,
    int workers
){
    const LearningParameters learning_parameters {resolve_learning(settings.learning)};
    const size_t doubles {
        2 * ndims + GBSwarmTopology::memory_size(settings.particles, ndims)
        + InertiaState::memory_size(
            resolve_inertia(settings.inertia),
            settings.particles,
            settings.iterations
        )
        + LearningState::memory_size(learning_parameters, settings.particles, ndims)
        + count_values(learning_parameters, settings.particles)
        + count_intervals(learning_parameters, ndims, workers)
        + static_cast<size_t>(std::max(settings.iterations, 0))
    };
    return sizeof(SharedRun) + static_cast<size_t>(std::max(workers, 0)) * sizeof(WorkerBest)
        + doubles * sizeof(double);
}


/**
 * @brief Intervals of the personal bests, one object per worker. Without memory if the learning
 * method does not use them.
 */
inline std::vector<BestIntervals> split_worker_intervals(
    const SharedRun& run,
    const SharedArrays& arrays
){
    const size_t workers {static_cast<size_t>(run.workers)};
    if(!get_learning_info(run.learning_parameters.method).uses_intervals){
        return std::vector<BestIntervals>(workers);
    }
    return pso_detail::split_intervals(arrays.intervals_memory, workers, run.ndims);
}


/**
 * @brief Main program: fill the shared memory with the settings and the initial state of a run.
 *
 * Must be called before any worker calls run_worker.
 *
 * @param memory Shared memory of at least memory_size bytes.
 * @param ndims Number of dimensions.
 * @param lo Lower bounds in physical coordinates.
 * @param hi Upper bounds in physical coordinates.
 * @param settings Settings of the run. Output settings (console, files) are ignored.
 * @param workers Number of worker processes that will take part.
 * @param threads_per_worker Threads that move the particles of a group, in every worker.
 * @param group_size Number of particles a worker takes and evaluates at once.
 * @throws std::invalid_argument if a setting or bound is invalid.
 */
inline void prepare_run(
    std::byte* memory,
    size_t ndims,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    const PSOSettings& settings,
    int workers,
    int threads_per_worker,
    size_t group_size
){

    const auto started {pso_detail::Clock::now()};

    if(workers < 1 || threads_per_worker < 1 || group_size < 1){
        throw std::invalid_argument(
            "workers, threads_per_worker and group_size must be at least 1!"
        );
    }

    std::vector<double> search_lo, search_hi;
    pso_detail::validate_and_build_bounds(ndims, lo, hi, settings, search_lo, search_hi);

    //Construct the header directly in the shared memory (placement new). All counters start at 0.
    SharedRun* run {new(memory) SharedRun{}};
    run->nparticles = settings.particles;
    run->ndims = ndims;
    run->group_size = group_size;
    run->iterations = settings.iterations;
    run->workers = workers;
    run->threads_per_worker = threads_per_worker;
    run->inertia_parameters = resolve_inertia(settings.inertia);
    run->learning_parameters = resolve_learning(settings.learning);
    run->acceleration1 = settings.acceleration1;
    run->acceleration2 = settings.acceleration2;
    run->max_velocity_rate = settings.max_velocity_rate;
    run->seed = settings.seed;
    run->started = started;

    const SharedArrays arrays {get_arrays(memory)};
    std::copy(search_lo.begin(), search_lo.end(), arrays.lo);
    std::copy(search_hi.begin(), search_hi.end(), arrays.hi);

    //Initialize the swarm, inertia weights and learning method. These objects are only views, the
    //values are written to the shared memory.
    GBSwarmTopology swarm_state(settings.particles, ndims, arrays.swarm);
    swarm_state.initialize(
        settings.seed,
        settings.initial_velocity_rate,
        settings.max_velocity_rate
    );

    InertiaState inertia_state(
        run->inertia_parameters,
        settings.particles,
        settings.iterations,
        arrays.inertia_memory
    );
    inertia_state.initialize(settings.seed);

    LearningState learning_state(
        run->learning_parameters, settings.particles, ndims, arrays.learning_memory
    );
    learning_state.initialize();
    for(BestIntervals& part : split_worker_intervals(*run, arrays)){
        part.reset();
    }
}


/**
 * @brief Worker process: wait until the given number of iterations is finished.
 *
 * Checks in a tight loop at first, then gives other programs a chance to run, then sleeps between
 * the checks (see pso_workers_constants.hpp).
 *
 * @param short_sleep The timer of this worker.
 * @return False if the run was aborted.
 */
inline bool wait_for_iteration(
    const SharedRun& run,
    int finished,
    ShortSleep& short_sleep
){
    for(int round = 0; run.finished.load(std::memory_order_acquire) < finished; ++round){
        if(run.aborted.load(std::memory_order_relaxed)){
            return false;
        }
        if(round < SPIN_ROUNDS){
#if defined(__x86_64__) || defined(_M_X64)
            //Tells the CPU that this is a waiting loop, which saves power.
            _mm_pause();
#endif
        }
        else if(round < SPIN_ROUNDS + YIELD_ROUNDS){
            std::this_thread::yield();
        }
        else{
            short_sleep.sleep(SLEEP_TIME);
        }
    }
    return true;
}


/**
 * @brief Update the global best from the results of all workers.
 *
 * Gives the same result as pso_detail::update_global_best. Only improved personal bests need to be
 * compared, because the others were already no better than the global best. On a tie the particle
 * with the lowest index is used.
 */
inline void update_global_best(
    GBSwarmTopology& swarm_state,
    const WorkerBest* worker_bests,
    int workers
){
    WorkerBest best {worker_bests[0]};
    for(int k = 1; k < workers; ++k){
        const WorkerBest& other {worker_bests[k]};
        if(other.value < best.value
           || (other.value == best.value && other.particle_idx < best.particle_idx)){
            best = other;
        }
    }
    if(best.value < swarm_state.gbest_val){
        swarm_state.gbest_val = best.value;
        const double* position {&swarm_state.pbest_pos[best.particle_idx * swarm_state.ndims]};
        std::copy(position, position + swarm_state.ndims, swarm_state.gbest_pos.begin());
    }
}


/**
 * @brief Worker process: take part in a run until it is finished.
 *
 * All workers call this function at the same time with the same shared memory. The steps are
 * described at the top of this file.
 *
 * @tparam Objective Any callable with the signature
 * void f(const double* X, size_t n, size_t ndims, double* values).
 * @param memory Shared memory, filled by prepare_run.
 * @param objective Objective to minimize. X holds n positions in physical coordinates (row-major,
 *                  n x ndims, n at most the group size), and the n objective values must be written
 *                  to values.
 * @return False if the run was aborted.
 */
template <typename Objective>
bool run_worker(std::byte* memory, Objective& objective){

    //Views into the shared memory: all workers see and modify the same swarm.
    SharedRun& run {get_run(memory)};
    const size_t nparticles {run.nparticles};
    const size_t ndims {run.ndims};
    const size_t group_size {std::min(run.group_size, nparticles)};
    const int threads {run.threads_per_worker};
    const SharedArrays arrays {get_arrays(memory)};
    //fetch_add returns the value before the addition, so every worker gets a different index.
    const auto worker_idx {run.joined.fetch_add(1, std::memory_order_relaxed)};
    WorkerBest& shared_best {arrays.worker_bests[worker_idx]};
    GBSwarmTopology swarm_state(nparticles, ndims, arrays.swarm);
    InertiaState inertia_state(
        run.inertia_parameters,
        nparticles,
        run.iterations,
        arrays.inertia_memory
    );
    LearningState learning_state(
        run.learning_parameters,
        nparticles,
        ndims,
        arrays.learning_memory
    );
    std::vector<BestIntervals> intervals {split_worker_intervals(run, arrays)};
    BestIntervals& own_intervals {intervals[static_cast<size_t>(worker_idx)]};

    //Data of this worker only: bounds, settings, and the positions and values of the current group.
    const std::vector<double> search_lo(arrays.lo, arrays.lo + ndims);
    const std::vector<double> search_hi(arrays.hi, arrays.hi + ndims);
    std::vector<double> xphys(group_size * ndims);
    std::vector<double> fvals(group_size);
    LearnerList learner_list;
    ShortSleep short_sleep;
    PSOSettings settings;
    settings.acceleration1 = run.acceleration1;
    settings.acceleration2 = run.acceleration2;
    settings.max_velocity_rate = run.max_velocity_rate;
    settings.seed = run.seed;

    for(int iteration = 0; iteration < run.iterations; ++iteration){

        //PARALLEL PHASE: all workers move and evaluate particles.

        //Best improved personal best among this worker's particles.
        WorkerBest best {std::numeric_limits<double>::infinity(), 0, 0, 0};
        while(true){

            //1. Take the next group: particles first ... first + count - 1. fetch_add reads and
            //   increases the counter in one step, so no two workers get the same group. The order
            //   of memory accesses does not matter here (relaxed), only the counter itself.
            const size_t first {run.next_particle.fetch_add(group_size, std::memory_order_relaxed)};
            if(first >= nparticles){
                break;
            }
            if(run.aborted.load(std::memory_order_relaxed)){
                return false;
            }
            //The last group can be smaller.
            const size_t count {std::min(group_size, nparticles - first)};

            //2. Learn step, once there are personal bests. It can take many calls of the objective,
            //   so check before each one whether the run was aborted.
            if(learning_state.uses_trials && iteration > 0){
                auto evaluate = [&](
                    const double* X,
                    size_t n,
                    size_t dim,
                    double* values
                ){
                    if(run.aborted.load(std::memory_order_relaxed)){
                        return false;
                    }
                    objective(X, n, dim, values);
                    return true;
                };
                best.trials += learn_dimensions(
                    learning_state,
                    pso_detail::get_learn_input(swarm_state, search_lo, search_hi),
                    first,
                    count,
                    evaluate,
                    xphys.data(),
                    fvals.data(),
                    learner_list
                );
                if(run.aborted.load(std::memory_order_relaxed)){
                    return false;
                }
            }

            //3. Move the particles of the group. With static scheduling each thread gets one block
            //   of consecutive particles, so threads rarely write to the same cache line.
            #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
            for(size_t k = 0; k < count; ++k){
                const double inertia_weight {
                    inertia_state.get_inertia_weight(first + k, iteration)
                };
                pso_detail::update_particle(
                    swarm_state,
                    learning_state,
                    first + k,
                    iteration,
                    inertia_weight,
                    settings,
                    search_lo,
                    search_hi,
                    &xphys[k * ndims]
                );
            }

            //4. Evaluate the group.
            objective(static_cast<const double*>(xphys.data()), count, ndims, fvals.data());

            //5. Update the personal bests, or store the values if the personal bests must not
            //   change yet. The best value and the number of successes are collected locally and
            //   shared once at the end, because frequent writes to shared memory are slow.
            if(learning_state.reads_other_bests){
                std::copy(
                    fvals.begin(),
                    fvals.begin() + static_cast<std::ptrdiff_t>(count),
                    arrays.values + first
                );
            }
            for(size_t k = 0; k < count; ++k){
                const size_t particle_idx {first + k};
                if(inertia_state.uses_values){
                    inertia_state.record_value(
                        particle_idx,
                        fvals[k],
                        swarm_state.pbest_val[particle_idx],
                        best.successes
                    );
                }
                if(learning_state.uses_intervals){
                    pso_detail::include_personal_best(
                        own_intervals,
                        swarm_state,
                        particle_idx,
                        fvals[k]
                    );
                }
                //False for NaN.
                const bool improved {fvals[k] < swarm_state.pbest_val[particle_idx]};
                if(!learning_state.reads_other_bests){
                    pso_detail::update_personal_best(swarm_state, particle_idx, fvals[k]);
                    learning_state.record_result(particle_idx, improved);
                }
                //A worker's groups have increasing indices, so on a tie the lowest index is kept.
                if(improved && fvals[k] < best.value){
                    best.value = fvals[k];
                    best.particle_idx = particle_idx;
                }
            }
        }

        //6. No particles left: share this worker's result.
        shared_best = best;

        //SERIAL PHASE: the last worker to arrive completes the iteration, the others wait.
        if(run.arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == run.workers){
            if(learning_state.reads_other_bests){
                pso_detail::update_personal_bests(
                    swarm_state,
                    learning_state,
                    {arrays.values, nparticles}
                );
            }
            if(learning_state.uses_intervals){
                pso_detail::finish_intervals(learning_state, intervals, arrays.lo, arrays.hi);
            }
            update_global_best(swarm_state, arrays.worker_bests, run.workers);
            if(learning_state.uses_trials){
                pso_detail::finish_trials(swarm_state, learning_state);
                for(int k = 0; k < run.workers; ++k){
                    run.trials += static_cast<long long>(arrays.worker_bests[k].trials);
                }
            }
            arrays.loss_history[iteration] =
                pso_detail::get_reported_best(swarm_state, learning_state).value;

            //Inertia weights of the next iteration.
            size_t successes {0};
            if(run.inertia_parameters.method == InertiaMethod::SuccessRate){
                for(int k = 0; k < run.workers; ++k){
                    successes += arrays.worker_bests[k].successes;
                }
            }
            inertia_state.finish_iteration(
                iteration,
                swarm_state.pbest_val,
                swarm_state.gbest_val,
                successes
            );

            //Reset the counters, then start the next iteration. finished must be changed last,
            //because the other workers continue as soon as they see it.
            run.arrived.store(0, std::memory_order_relaxed);
            run.next_particle.store(0, std::memory_order_relaxed);
            run.finished.store(iteration + 1, std::memory_order_release);
        }
        else if(!wait_for_iteration(run, iteration + 1, short_sleep)){
            return false;
        }
    }
    return true;
}


/**
 * @brief Main program: read the result of a finished run from the shared memory.
 *
 * Of the timings, only the total duration since prepare_run is available.
 */
inline PSOResult collect_run(std::byte* memory){
    const SharedRun& run {get_run(memory)};
    const SharedArrays arrays {get_arrays(memory)};
    const GBSwarmTopology swarm_state(run.nparticles, run.ndims, arrays.swarm);

    const LearningState learning_state(
        run.learning_parameters,
        run.nparticles,
        run.ndims,
        arrays.learning_memory
    );
    const pso_detail::ReportedBest best {
        pso_detail::get_reported_best(swarm_state, learning_state)
    };

    PSOResult result;
    result.best_val = best.value;
    result.best_pos.resize(run.ndims);
    for(size_t d = 0; d < run.ndims; ++d){
        result.best_pos[d] = arrays.lo[d] + best.position[d] * (arrays.hi[d] - arrays.lo[d]);
    }
    result.loss_history.assign(arrays.loss_history, arrays.loss_history + run.iterations);
    result.inertia_history =
        InertiaState(run.inertia_parameters, run.nparticles, run.iterations, arrays.inertia_memory)
            .collect_history();
    result.evaluations =
        static_cast<long long>(run.nparticles) * run.iterations + run.trials;
    result.diagnostics = PSODiagnostics(run.workers * run.threads_per_worker, false, false);
    result.diagnostics.evaluations = result.evaluations;
    result.diagnostics.total_s = pso_detail::seconds_between(run.started, pso_detail::Clock::now());
    return result;
}

} //namespace pso_workers
