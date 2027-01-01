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
 *      for every turn:                           (one per iteration. Swarms that take turns: one
 *                                                 per iteration and swarm)
 *          while there are particles left:
 *              take the next group of particles
 *              learn                               (only learning methods with uses_trials)
 *              move them                           (on threads_per_worker threads)
 *              evaluate them in one call
 *              update their personal bests
 *          wait for the other workers              (the last one to arrive updates the global best,
 *                                                   the context and the inertia weights)
 *
 * A group is a range of consecutive particles of the turn. If several swarms move at the same time
 * (parallel_swarms), it can contain particles of more than one. Its size is 1 for objectives that
 * take one point per call. Groups are handed out by a shared counter, so faster workers take more
 * of them.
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
 * completes the turn and then increments `finished`. This write uses memory order
 * release and the waiting workers read it with acquire, which guarantees that they also see all
 * data written before it.
 *
 * Layout of the shared memory (number of elements in brackets):
 *      SharedRun
 *      WorkerBest        (workers x swarms per turn)
 *      swarms            (pso_detail::count_swarm_doubles)
 *      context           (SwarmContext::memory_size, only with part swarms)
 *      values            (particles of a turn, only with reads_other_bests)
 *      lo                (ndims)
 *      hi                (ndims)
 *      loss history      (iterations)
 * SharedRun and WorkerBest fill whole cache lines, so the first swarm starts on a new one.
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
#include <deque>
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
    pso_detail::SwarmSetup setup;
    size_t nswarms;          //Number of swarms.
    size_t swarms_per_turn;  //Number of swarms that move at the same time: 1 or nswarms.
    size_t group_size;       //Number of particles a worker takes at once.
    int workers;             //Number of worker processes.
    int threads_per_worker;  //Threads that move the particles of a group, in every worker.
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
    //Index of the next particle that no worker has taken yet in this turn.
    alignas(CACHE_LINE_BYTES) std::atomic<size_t> next_particle;
    //Number of workers that have finished their part of this turn.
    alignas(CACHE_LINE_BYTES) std::atomic<int> arrived;
    //Number of completed turns: nswarms / swarms_per_turn per iteration.
    alignas(CACHE_LINE_BYTES) std::atomic<size_t> finished;
    alignas(CACHE_LINE_BYTES) std::atomic<int> aborted;  //1: stop as soon as possible.
    //Evaluations of the learn steps, and of the combined points of parallel swarms. Updated by the
    //last worker to arrive.
    long long extra_evaluations;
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
 * @brief Result of one worker for one swarm of a turn, used to update its global best.
 */
struct alignas(CACHE_LINE_BYTES) WorkerBest {
    double value;         //Best improved personal best among its particles, or +infinity.
    size_t particle_idx;  //Particle of the swarm with this value.
    size_t successes;     //Number of improved particles, if the inertia method uses it.
    size_t trials;        //Number of evaluations in the learn step.
};


/**
 * @brief Number of particles that move in one turn.
 */
inline size_t count_turn_particles(const pso_detail::SwarmSetup& setup){
    return count_swarms_per_turn(setup.multi_swarm) * setup.nparticles;
}

/**
 * @brief Number of doubles needed for the shared objective values. 0 if the learning method does
 * not need them.
 */
inline size_t count_values(const pso_detail::SwarmSetup& setup){
    return get_learning_info(setup.learning.method).reads_other_bests
        ? round_to_cache_line(count_turn_particles(setup))
        : 0;
}


/**
 * @brief Pointers to the parts of the shared memory that follow SharedRun.
 *
 * The parts are stored one after another, in the order of the members. Every process maps the
 * memory to different addresses, so each one calculates its own pointers.
 */
struct SharedArrays {
    WorkerBest* worker_bests;  //One element per worker and swarm of a turn (row-major).
    double* swarms;            //Blocks of all swarms, see pso_detail::build_swarms.
    double* context;           //Block of the context, see SwarmContext. Can be empty.
    double* values;            //Objective values of a turn. Can be empty, see count_values.
    double* lo;                //Lower bounds, one per dimension.
    double* hi;                //Upper bounds, one per dimension.
    double* loss_history;      //Best value found so far, one per iteration.

    SharedArrays(
        std::byte* memory,
        const pso_detail::SwarmSetup& setup,
        int workers
    ){

        //The shared memory consists of plain bytes. reinterpret_cast gives them a type, and pointer
        //arithmetic then counts in elements of that type.
        worker_bests = reinterpret_cast<WorkerBest*>(memory + sizeof(SharedRun));

        //Skip the WorkerBests. Everything after them consists of doubles.
        const size_t swarms_per_turn {count_swarms_per_turn(setup.multi_swarm)};
        swarms = reinterpret_cast<double*>(
            worker_bests + static_cast<size_t>(workers) * swarms_per_turn
        );
        context =
            swarms + pso_detail::count_swarm_doubles(setup, static_cast<size_t>(workers));
        values = context + SwarmContext::memory_size(setup.multi_swarm, setup.ndims);
        lo = values + count_values(setup);
        hi = lo + setup.ndims;
        loss_history = hi + setup.ndims;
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
    return SharedArrays(memory, run.setup, run.workers);
}

/**
 * @brief Number of bytes of shared memory needed by a run.
 */
inline size_t memory_size(
    const PSOSettings& settings,
    size_t ndims,
    int workers
){
    const pso_detail::SwarmSetup setup {pso_detail::resolve_setup(settings, ndims)};
    const size_t worker_count {static_cast<size_t>(std::max(workers, 0))};
    const size_t doubles {
        2 * ndims + pso_detail::count_swarm_doubles(setup, worker_count)
        + SwarmContext::memory_size(setup.multi_swarm, ndims)
        + count_values(setup)
        + static_cast<size_t>(std::max(settings.iterations, 0))
    };
    const size_t bests {worker_count * count_swarms_per_turn(setup.multi_swarm)};
    return sizeof(SharedRun) + bests * sizeof(WorkerBest) + doubles * sizeof(double);
}


/**
 * @brief View the swarms of a prepared run.
 *
 * @param lo Lower bounds of all dimensions, in physical coordinates.
 * @param hi Upper bounds of all dimensions, in physical coordinates.
 */
inline std::deque<pso_detail::SubSwarm> view_swarms(
    const SharedRun& run,
    const SharedArrays& arrays,
    const std::vector<double>& lo,
    const std::vector<double>& hi
){
    return pso_detail::build_swarms(
        run.setup,
        lo,
        hi,
        static_cast<size_t>(run.workers),
        arrays.swarms
    );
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

    pso_detail::validate_run(ndims, lo, hi, settings);

    //Construct the header directly in the shared memory (placement new). All counters start at 0.
    SharedRun* run {new(memory) SharedRun{}};
    run->setup = pso_detail::resolve_setup(settings, ndims);
    run->nswarms = count_swarms(run->setup.multi_swarm);
    run->swarms_per_turn = count_swarms_per_turn(run->setup.multi_swarm);
    run->group_size = group_size;
    run->workers = workers;
    run->threads_per_worker = threads_per_worker;
    run->acceleration1 = settings.acceleration1;
    run->acceleration2 = settings.acceleration2;
    run->max_velocity_rate = settings.max_velocity_rate;
    run->seed = settings.seed;
    run->started = started;

    const SharedArrays arrays {get_arrays(memory)};
    std::copy(lo.begin(), lo.end(), arrays.lo);
    std::copy(hi.begin(), hi.end(), arrays.hi);

    //Initialize the swarms. These objects are only views, the values are written to the shared
    //memory.
    std::deque<pso_detail::SubSwarm> swarms {view_swarms(*run, arrays, lo, hi)};
    SwarmContext context(run->setup.multi_swarm, ndims, arrays.context);
    pso_detail::initialize_swarms(swarms, context, settings);

    //The workers start with the first turn. All other turns are prepared by the last worker to
    //arrive.
    pso_detail::start_turn(
        swarms,
        pso_detail::make_turn(swarms, 0, run->swarms_per_turn),
        context,
        0,
        settings.seed
    );
}


/**
 * @brief Worker process: wait until the given number of turns is finished.
 *
 * Checks in a tight loop at first, then gives other programs a chance to run, then sleeps between
 * the checks (see pso_workers_constants.hpp).
 *
 * @param short_sleep The timer of this worker.
 * @return False if the run was aborted.
 */
inline bool wait_for_turn(
    const SharedRun& run,
    size_t finished,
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
 * @brief Update the global best of a swarm from the results of all workers.
 *
 * Gives the same result as pso_detail::update_global_best. Only improved personal bests need to be
 * compared, because the others were already no better than the global best. On a tie the particle
 * with the lowest index is used.
 *
 * @param worker_bests Result of the first worker for this swarm.
 * @param stride Distance to the result of the next worker.
 */
inline void update_global_best(
    GBSwarmTopology& swarm_state,
    const WorkerBest* worker_bests,
    size_t workers,
    size_t stride
){
    WorkerBest best {worker_bests[0]};
    for(size_t k = 1; k < workers; ++k){
        const WorkerBest& other {worker_bests[k * stride]};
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

    SharedRun& run {get_run(memory)};
    const size_t nparticles {run.setup.nparticles};
    const size_t ndims {run.setup.ndims};
    const size_t swarms_per_turn {run.swarms_per_turn};
    const size_t turn_particles {swarms_per_turn * nparticles};
    const size_t group_size {std::min(run.group_size, turn_particles)};
    const int threads {run.threads_per_worker};
    const SharedArrays arrays {get_arrays(memory)};
    //fetch_add returns the value before the addition, so every worker gets a different index.
    const size_t worker_idx {
        static_cast<size_t>(run.joined.fetch_add(1, std::memory_order_relaxed))
    };

    //Views into the shared memory: all workers see and modify the same swarms.
    const std::vector<double> search_lo(arrays.lo, arrays.lo + ndims);
    const std::vector<double> search_hi(arrays.hi, arrays.hi + ndims);
    std::deque<pso_detail::SubSwarm> swarms {view_swarms(run, arrays, search_lo, search_hi)};
    SwarmContext context(run.setup.multi_swarm, ndims, arrays.context);

    //Data of this worker only: the points and values of the current group, and the settings.
    std::vector<double> points(group_size * ndims);
    std::vector<double> fvals(group_size);
    std::vector<double> trial_positions;  //Of a part swarm, before they are completed.
    if(!context.value.empty() && swarms.front().learning_state.uses_trials){
        trial_positions.resize(group_size * swarms.front().part.ndims);
    }
    //Best improved personal best among this worker's particles, for every swarm of the turn.
    std::vector<WorkerBest> bests(swarms_per_turn);
    std::vector<size_t> successes(swarms_per_turn);  //Sum of all workers, see finish_turn.
    LearnerList learner_list;
    ShortSleep short_sleep;
    PSOSettings settings;
    settings.acceleration1 = run.acceleration1;
    settings.acceleration2 = run.acceleration2;
    settings.max_velocity_rate = run.max_velocity_rate;
    settings.seed = run.seed;

    //Evaluate the combined point of parallel swarms, see pso_detail::update_context.
    auto evaluate_point = [&](const double* point){
        double value {0.0};
        objective(point, 1, ndims, &value);
        return value;
    };

    const size_t turns_per_iteration {run.nswarms / swarms_per_turn};
    const size_t turns {static_cast<size_t>(run.setup.iterations) * turns_per_iteration};
    for(size_t turn_idx = 0; turn_idx < turns; ++turn_idx){
        const int iteration {static_cast<int>(turn_idx / turns_per_iteration)};
        const pso_detail::Turn turn {
            pso_detail::make_turn(
                swarms,
                (turn_idx % turns_per_iteration) * swarms_per_turn,
                swarms_per_turn
            )
        };
        //The same for all swarms.
        const LearningState& learning_state {swarms.front().learning_state};

        //PARALLEL PHASE: all workers move and evaluate particles.

        std::fill(
            bests.begin(),
            bests.end(),
            WorkerBest{std::numeric_limits<double>::infinity(), 0, 0, 0}
        );
        while(true){

            //1. Take the next group: particles first ... first + count - 1. fetch_add reads and
            //   increases the counter in one step, so no two workers get the same group. The order
            //   of memory accesses does not matter here (relaxed), only the counter itself.
            const size_t first {run.next_particle.fetch_add(group_size, std::memory_order_relaxed)};
            if(first >= turn_particles){
                break;
            }
            if(run.aborted.load(std::memory_order_relaxed)){
                return false;
            }
            //The last group can be smaller.
            const size_t count {std::min(group_size, turn_particles - first)};

            //2. Learn step, once there are personal bests. It can take many calls of the objective,
            //   so check before each one whether the run was aborted. The particles of every swarm
            //   in the group learn separately.
            size_t learned {0};
            while(learning_state.uses_trials && iteration > 0 && learned < count){
                const pso_detail::TurnParticle particle {
                    pso_detail::find_particle(swarms, turn, nparticles, first + learned)
                };
                const size_t learners {
                    std::min(count - learned, nparticles - particle.particle_idx)
                };
                pso_detail::SubSwarm& swarm {*particle.swarm};
                //A full swarm writes its trials directly to the points.
                const bool needs_context {swarm.part.needs_context};
                std::vector<double>& positions {needs_context ? trial_positions : points};
                auto evaluate = [&](
                    const double* X,
                    size_t n,
                    size_t /*dim*/,
                    double* values
                ){
                    if(run.aborted.load(std::memory_order_relaxed)){
                        return false;
                    }
                    if(needs_context){
                        pso_detail::complete_points(swarm.part, context, X, n, points.data());
                    }
                    objective(static_cast<const double*>(points.data()), n, ndims, values);
                    return true;
                };
                bests[particle.swarm_idx - turn.first_swarm].trials += learn_dimensions(
                    swarm.learning_state,
                    pso_detail::get_learn_input(swarm.swarm_state, swarm.lo, swarm.hi),
                    particle.particle_idx,
                    learners,
                    evaluate,
                    positions.data(),
                    fvals.data(),
                    learner_list
                );
                if(run.aborted.load(std::memory_order_relaxed)){
                    return false;
                }
                learned += learners;
            }

            //3. Move the particles of the group. With static scheduling each thread gets one block
            //   of consecutive particles, so threads rarely write to the same cache line.
            #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
            for(size_t k = 0; k < count; ++k){
                pso_detail::advance_particle(
                    swarms,
                    pso_detail::find_particle(swarms, turn, nparticles, first + k),
                    context,
                    iteration,
                    settings,
                    &points[k * ndims]
                );
            }

            //4. Evaluate the group.
            objective(static_cast<const double*>(points.data()), count, ndims, fvals.data());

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
                const pso_detail::TurnParticle particle {
                    pso_detail::find_particle(swarms, turn, nparticles, first + k)
                };
                pso_detail::SubSwarm& swarm {*particle.swarm};
                WorkerBest& best {bests[particle.swarm_idx - turn.first_swarm]};
                const bool improved {
                    pso_detail::record_evaluation(
                        swarm.swarm_state,
                        swarm.inertia_state,
                        swarm.learning_state,
                        particle.particle_idx,
                        fvals[k],
                        best.successes,
                        swarm.intervals[worker_idx]
                    )
                };
                //A worker's groups have increasing indices, so on a tie the lowest index is kept.
                if(improved && fvals[k] < best.value){
                    best.value = fvals[k];
                    best.particle_idx = particle.particle_idx;
                }
            }
        }

        //6. No particles left: share this worker's results.
        std::copy(
            bests.begin(),
            bests.end(),
            arrays.worker_bests + worker_idx * swarms_per_turn
        );

        //SERIAL PHASE: the last worker to arrive completes the turn, the others wait.
        if(run.arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == run.workers){
            const size_t workers {static_cast<size_t>(run.workers)};
            for(size_t k = 0; k < swarms_per_turn; ++k){
                pso_detail::SubSwarm& swarm {swarms[turn.first_swarm + k]};
                if(learning_state.reads_other_bests){
                    pso_detail::update_personal_bests(
                        swarm.swarm_state,
                        swarm.learning_state,
                        {arrays.values + k * nparticles, nparticles}
                    );
                }
                if(learning_state.uses_intervals){
                    pso_detail::finish_intervals(
                        swarm.learning_state,
                        swarm.intervals,
                        swarm.lo.data(),
                        swarm.hi.data()
                    );
                }
                const WorkerBest* worker_bests {arrays.worker_bests + k};
                update_global_best(swarm.swarm_state, worker_bests, workers, swarms_per_turn);

                //Counters of all workers. They stay 0 if the methods do not use them.
                successes[k] = 0;
                for(size_t worker = 0; worker < workers; ++worker){
                    const WorkerBest& result {worker_bests[worker * swarms_per_turn]};
                    successes[k] += result.successes;
                    run.extra_evaluations += static_cast<long long>(result.trials);
                }
            }
            run.extra_evaluations += static_cast<long long>(
                pso_detail::finish_turn(
                    swarms,
                    turn,
                    context,
                    iteration,
                    successes,
                    evaluate_point
                )
            );
            if(turn.first_swarm + turn.nswarms == run.nswarms){
                arrays.loss_history[iteration] =
                    pso_detail::get_best_of_run(swarms, context).value;
            }

            //Prepare the next turn: reset the counters, then let the other workers continue, which
            //they do as soon as they see the change of finished. It must therefore come last.
            const size_t next {turn_idx + 1};
            pso_detail::start_turn(
                swarms,
                pso_detail::make_turn(
                    swarms,
                    (next % turns_per_iteration) * swarms_per_turn,
                    swarms_per_turn
                ),
                context,
                static_cast<int>(next / turns_per_iteration),
                run.seed
            );
            run.arrived.store(0, std::memory_order_relaxed);
            run.next_particle.store(0, std::memory_order_relaxed);
            run.finished.store(next, std::memory_order_release);
        }
        else if(!wait_for_turn(run, turn_idx + 1, short_sleep)){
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
    const pso_detail::SwarmSetup& setup {run.setup};
    const SharedArrays arrays {get_arrays(memory)};
    const std::vector<double> lo(arrays.lo, arrays.lo + setup.ndims);
    const std::vector<double> hi(arrays.hi, arrays.hi + setup.ndims);
    const std::deque<pso_detail::SubSwarm> swarms {view_swarms(run, arrays, lo, hi)};
    const SwarmContext context(setup.multi_swarm, setup.ndims, arrays.context);
    const pso_detail::ReportedBest best {pso_detail::get_best_of_run(swarms, context)};

    PSOResult result;
    result.best_val = best.value;
    result.best_pos.resize(setup.ndims);
    for(size_t d = 0; d < setup.ndims; ++d){
        result.best_pos[d] = lo[d] + best.position[d] * (hi[d] - lo[d]);
    }
    result.loss_history.assign(arrays.loss_history, arrays.loss_history + setup.iterations);
    result.inertia_history = pso_detail::collect_inertia_history(swarms);
    result.evaluations =
        static_cast<long long>(run.nswarms * setup.nparticles) * setup.iterations
        + run.extra_evaluations;
    result.diagnostics = PSODiagnostics(run.workers * run.threads_per_worker, false, false);
    result.diagnostics.evaluations = result.evaluations;
    result.diagnostics.total_s = pso_detail::seconds_between(run.started, pso_detail::Clock::now());
    return result;
}

} //namespace pso_workers
