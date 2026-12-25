/**
 * @file pso_workers.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief PSO run by several worker processes on one swarm in shared memory.
 *
 * Meant for objectives that only run on one thread per process, i.e. Python. Every worker process
 * runs run_worker():
 *
 *      for every iteration:
 *          while there are free particles:         (shared counter next_particle)
 *              take the next group
 *              move it                             (on the worker's threads)
 *              evaluate it in one call
 *              update its personal bests
 *          write down the best of its own particles
 *          wait until every worker is here         (the last one to arrive compares those and
 *                                                   updates the global best and, if they depend on
 *                                                   the swarm, the inertia weights)
 *
 * If particles learn from the personal bests of others (LearningState::reads_other_bests), those
 * must not change while any worker still moves particles. Then the workers only write down the
 * values, and the last one to arrive updates the personal bests of all particles, before the global
 * best.
 *
 * A group is one particle for an objective that takes one point, and several for a vectorized one.
 * Groups always start at the same particles (0, group_size, 2 group_size, ...), whichever worker
 * takes them.
 *
 * Nested parallelism: a worker process may move the particles of its group on several threads
 * (threads_per_worker, OpenMP). The objective call and the personal bests stay on the worker's own
 * thread, because a process has only one Python interpreter. Fewer processes keep fewer copies of
 * the objective in memory. One thread per worker (every core its own process) is the default, and
 * usually the fastest way to split the cores.
 *
 * The update rule is the one in pso.hpp, the same functions are called. Within an iteration a
 * particle only touches its own data and reads the global best, which does not change until every
 * worker is done. Its random numbers only depend on (seed, iteration, particle). So it does not
 * matter which worker takes which particle: every run is bit for bit the same as a serial one.
 *
 * How the workers stay in step: nothing is sent between them during a run. The operating system
 * shows the same memory to every process, so what one worker writes, the others can read. During an
 * iteration a worker only writes to the particles it took. At the end it adds 1 to `arrived` and
 * waits for `finished` to change. The last worker to arrive updates the global best and then
 * changes `finished`, which starts the next iteration. The release (on writing) and acquire (on
 * reading) of `finished` guarantee that a worker that sees the change also sees everything written
 * before it.
 *
 * Layout of the shared memory:
 *      SharedRun
 *      WorkerBest        (workers)
 *      swarm             (GBSwarmTopology::memory_size)
 *      inertia weights   (InertiaState::memory_size)
 *      learning          (LearningState::memory_size)
 *      values            (nparticles, only if personal bests are updated at the end)
 *      lo                (ndims)
 *      hi                (ndims)
 *      loss history      (iterations)
 * Everything up to the swarm is a whole number of cache lines, so the swarm starts on a new one.
 *
 * The main program calls memory_size, prepare_run and collect_run, see gfo/workers.py.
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

namespace pso_workers {


/**
 * @brief Start of the shared memory: the settings, then what the workers use to coordinate.
 */
struct SharedRun {
    //Written by the main program before the workers start, only read after that.
    size_t nparticles;
    size_t ndims;
    size_t group_size;  //Particles a worker takes and evaluates at once.
    int iterations;
    int workers;
    //Threads that move the particles of a group, in every worker process.
    int threads_per_worker;
    //How the inertia weight is set. The numbers themselves are in inertia_memory.
    InertiaParameters inertia_parameters;
    //What the particles learn from. The numbers themselves are in learning_memory.
    LearningParameters learning_parameters;
    double acceleration1;
    double acceleration2;
    double max_velocity_rate;
    unsigned long long seed;
    //When the main program prepared the run. Only used for the run time.
    pso_detail::Clock::time_point started;

    //Counters that all worker processes share and change during the run (the threads inside a
    //worker never do). Atomic: when two workers add to one at the same moment, both additions count
    //and each worker gets a different number. Each has its own cache line (see CACHE_LINE_BYTES).

    //Workers that entered the run: gives each one its number.
    alignas(CACHE_LINE_BYTES) std::atomic<int> joined;
    //The next free particle of this iteration.
    alignas(CACHE_LINE_BYTES) std::atomic<size_t> next_particle;
    //Workers that found no free particle any more.
    alignas(CACHE_LINE_BYTES) std::atomic<int> arrived;
    //Finished iterations. Changing it starts the next one.
    alignas(CACHE_LINE_BYTES) std::atomic<int> finished;
    alignas(CACHE_LINE_BYTES) std::atomic<int> aborted;  //1: stop as soon as possible.
};

/**
 * @brief Make this process keep freed memory for its next arrays, instead of returning it to the
 * system. Linux (glibc) only.
 *
 * Numpy creates temporary arrays in every call of an objective. By default large ones are returned
 * at once, and the system has to prepare fresh memory for every call, which can take longer than
 * the calculation. Only called in worker processes, never in the user's program. The price: a
 * worker holds on to the most memory it ever needed.
 */
inline void keep_freed_memory(){
#ifdef __GLIBC__
    mallopt(M_MMAP_MAX, 0);         //Take large arrays from the normal pool too,
    mallopt(M_TRIM_THRESHOLD, -1);  //and never shrink that pool.
#endif
}

//Only lock-free atomics work between processes.
static_assert(std::atomic<size_t>::is_always_lock_free && std::atomic<int>::is_always_lock_free);


/**
 * @brief What a worker reports at the end of an iteration: the best personal best it improved, and
 * how many particles did. One per worker, each on its own cache line.
 */
struct alignas(CACHE_LINE_BYTES) WorkerBest {
    double value;  //+infinity if none of its particles improved.
    size_t particle_idx;
    //Its particles that improved. Only counted if the inertia method needs it.
    size_t successes;
};


/**
 * @brief Doubles the shared values take: one per particle if the personal bests are updated at the
 * end of the iteration.
 */
inline size_t count_values(const LearningParameters& learning_parameters, size_t nparticles){
    return get_learning_info(learning_parameters.method).reads_other_bests
        ? round_to_cache_line(nparticles)
        : 0;
}


/**
 * @brief Where each part of the shared memory starts.
 *
 * The shared memory is one long row of bytes, with the parts stored one after another:
 *
 *      | SharedRun | worker_bests | swarm | inertia | learning | values | lo | hi | loss_history |
 *
 * Each part starts where the previous one ends. Every process calculates the same places, so they
 * all find the same data. Nothing is copied: these are only addresses.
 */
struct SharedArrays {
    WorkerBest* worker_bests;  //One per worker.
    double* swarm;             //Positions, velocities and bests, see GBSwarmTopology.
    double* inertia_memory;    //Inertia weights, see InertiaState.
    //What the learning method remembers, see LearningState. Empty for the standard method.
    double* learning_memory;
    //This iteration's value of every particle. Empty if personal bests are updated right away.
    double* values;
    double* lo;            //Lower bounds, one per dimension.
    double* hi;            //Upper bounds, one per dimension.
    double* loss_history;  //Global best value, one per iteration.

    SharedArrays(
        std::byte* memory,
        size_t nparticles,
        size_t ndims,
        int iterations,
        int workers,
        const InertiaParameters& inertia_parameters,
        const LearningParameters& learning_parameters
    ){

        //The memory has no types, it is only bytes. reinterpret_cast tells the compiler what is
        //stored at an address. After that, "+ n" moves on by n objects of that type, not by n
        //bytes.
        worker_bests = reinterpret_cast<WorkerBest*>(memory + sizeof(SharedRun));

        //The swarm comes right after the last worker's best, so skip one WorkerBest per worker. The
        //swarm itself is not split between the workers: they take groups of it during the run
        //(next_particle).
        swarm = reinterpret_cast<double*>(worker_bests + workers);

        //From here on everything is a double.
        inertia_memory = swarm + GBSwarmTopology::memory_size(nparticles, ndims);
        learning_memory =
            inertia_memory + InertiaState::memory_size(inertia_parameters, nparticles, iterations);
        values =
            learning_memory + LearningState::memory_size(learning_parameters, nparticles, ndims);
        lo = values + count_values(learning_parameters, nparticles);
        hi = lo + ndims;
        loss_history = hi + ndims;
    }
};


//The one SharedRun of this run, which all processes share. It sits at the very start of the shared
//memory.
inline SharedRun& get_run(std::byte* memory){
    return *std::launder(reinterpret_cast<SharedRun*>(memory));
}

//Tell every worker to stop. Each one sees it before its next group, or while it waits for the
//others.
inline void abort_run(std::byte* memory){
    get_run(memory).aborted.store(1);
}

//The parts of the shared memory of a prepared run.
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

//Bytes of shared memory a run needs.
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
        + static_cast<size_t>(std::max(settings.iterations, 0))
    };
    return sizeof(SharedRun) + static_cast<size_t>(std::max(workers, 0)) * sizeof(WorkerBest)
        + doubles * sizeof(double);
}


/**
 * @brief Main program: check the input, then write the settings, the initial swarm and the inertia
 * weights to the shared memory.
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

    //Create the SharedRun inside the shared memory ("placement new"), instead of in this program's
    //own memory. Every counter starts at 0.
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

    //A swarm whose numbers live in the shared memory: every worker sees them.
    GBSwarmTopology swarm_state(settings.particles, ndims, arrays.swarm);
    swarm_state.initialize(
        settings.seed,
        settings.initial_velocity_rate,
        settings.max_velocity_rate
    );

    //The same for the inertia weights. Those known in advance are calculated once here, random
    //numbers included.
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
}


/**
 * @brief Worker process: wait until the given number of iterations is finished: spin, then yield
 * the core, then sleep (see pso_workers_constants.hpp).
 *
 * @return False if the run was aborted.
 */
inline bool wait_for_iteration(const SharedRun& run, int finished){
    for(int round = 0; run.finished.load(std::memory_order_acquire) < finished; ++round){
        if(run.aborted.load(std::memory_order_relaxed)){
            return false;
        }
        if(round < SPIN_ROUNDS){
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
        else if(round < SPIN_ROUNDS + YIELD_ROUNDS){
            std::this_thread::yield();
        }
        else{
            std::this_thread::sleep_for(SLEEP_TIME);
        }
    }
    return true;
}


/**
 * @brief Update the global best from the workers' bests. Same result as
 * pso_detail::update_global_best.
 *
 * A personal best that did not improve in this iteration cannot beat the global best, which already
 * was at least as good as all of them. So only the improved ones count. On a tie the particle with
 * the lowest index wins, as in the serial loop.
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
 * @brief Worker process: take part in a run until it is finished. This is the PSO loop of a
 * parallel run.
 *
 * All workers execute this function at the same time, on the same swarm. What a serial run does for
 * all particles, the workers do for whichever particles they take, and they meet at the end of
 * every iteration.
 *
 * @param memory The shared memory, filled by prepare_run.
 * @param objective Callable as void f(const double* X, size_t n, size_t ndims, double* values). X
 *                  holds n points (row-major, PHYSICAL coordinates), values must be filled with
 *                  their n values. n is at most the group size.
 * @return False if the run was aborted.
 */
template <typename Objective>
bool run_worker(std::byte* memory, Objective& objective){

    //Look at the shared memory. Nothing is copied: swarm_state is the same swarm in every worker.
    SharedRun& run {get_run(memory)};
    const size_t nparticles {run.nparticles};
    const size_t ndims {run.ndims};
    const size_t group_size {std::min(run.group_size, nparticles)};
    const int threads {run.threads_per_worker};
    const SharedArrays arrays {get_arrays(memory)};
    //joined counts up by one per worker, so every worker gets its own place for its best.
    WorkerBest& shared_best {
        arrays.worker_bests[run.joined.fetch_add(1, std::memory_order_relaxed)]
    };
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

    //This worker's own copy of everything that never changes, and its own points and values.
    const std::vector<double> search_lo(arrays.lo, arrays.lo + ndims);
    const std::vector<double> search_hi(arrays.hi, arrays.hi + ndims);
    std::vector<double> xphys(group_size * ndims);
    std::vector<double> fvals(group_size);
    PSOSettings settings;
    settings.acceleration1 = run.acceleration1;
    settings.acceleration2 = run.acceleration2;
    settings.max_velocity_rate = run.max_velocity_rate;
    settings.seed = run.seed;

    for(int iteration = 0; iteration < run.iterations; ++iteration){

        //PARALLEL PART. Take groups of particles until there are none left.

        //Best improvement among this worker's particles.
        WorkerBest best {std::numeric_limits<double>::infinity(), 0, 0};
        while(true){

            //1. Take the next free group: particles first ... first + count - 1. fetch_add returns
            //   the old value and adds to it in one step, so no two workers can ever get the same
            //   group.
            const size_t first {run.next_particle.fetch_add(group_size, std::memory_order_relaxed)};
            if(first >= nparticles){
                break;
            }
            if(run.aborted.load(std::memory_order_relaxed)){
                return false;
            }
            //The last group can be smaller.
            const size_t count {std::min(group_size, nparticles - first)};

            //2. Move the group. A particle only touches its own data, so the threads need no
            //   synchronization. Each thread gets one block of neighbouring particles, because
            //   neighbours share cache lines.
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

            //3. Call the user's objective on the group.
            objective(static_cast<const double*>(xphys.data()), count, ndims, fvals.data());

            //4. Update the personal bests, and remember the best of them. It is only shared after
            //   the last group, because writing to shared memory for every particle would be slow.
            //   The same goes for the number of successes. If other workers may still be reading
            //   these personal bests, only the values are shared, once for the group.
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
                if(!(fvals[k] < swarm_state.pbest_val[particle_idx])){
                    continue;
                }
                if(!learning_state.reads_other_bests){
                    pso_detail::update_personal_best(swarm_state, particle_idx, fvals[k]);
                }
                //Groups come in rising order, so on a tie the lower index is already in best.
                if(fvals[k] < best.value){
                    best = {fvals[k], particle_idx, best.successes};
                }
            }
        }

        //5. No free particles left. Share this worker's best.
        shared_best = best;

        //SERIAL PART. The global best can only be updated when every worker is done. The last
        //worker to arrive does it, so nobody has to be woken up for it. The others wait.
        if(run.arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == run.workers){
            if(learning_state.reads_other_bests){
                pso_detail::update_personal_bests(
                    swarm_state,
                    learning_state,
                    {arrays.values, nparticles}
                );
            }
            update_global_best(swarm_state, arrays.worker_bests, run.workers);
            arrays.loss_history[iteration] = swarm_state.gbest_val;

            //The next iteration's inertia weights, if they depend on the swarm. Successes: one
            //number per worker to add up.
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

            //Reset the counters for the next iteration, then start it. Changing finished must come
            //last, because the waiting workers continue as soon as they see it.
            run.arrived.store(0, std::memory_order_relaxed);
            run.next_particle.store(0, std::memory_order_relaxed);
            run.finished.store(iteration + 1, std::memory_order_release);
        }
        else if(!wait_for_iteration(run, iteration + 1)){
            return false;
        }
    }
    return true;
}


/**
 * @brief Main program: copy the result of a finished run out of the shared memory.
 *
 * Of the timings, only the total is measured (from prepare_run to here, without starting the
 * processes).
 */
inline PSOResult collect_run(std::byte* memory){
    const SharedRun& run {get_run(memory)};
    const SharedArrays arrays {get_arrays(memory)};
    const GBSwarmTopology swarm_state(run.nparticles, run.ndims, arrays.swarm);

    PSOResult result;
    result.best_val = swarm_state.gbest_val;
    result.best_pos.resize(run.ndims);
    for(size_t d = 0; d < run.ndims; ++d){
        result.best_pos[d] =
            arrays.lo[d] + swarm_state.gbest_pos[d] * (arrays.hi[d] - arrays.lo[d]);
    }
    result.loss_history.assign(arrays.loss_history, arrays.loss_history + run.iterations);
    result.inertia_history =
        InertiaState(run.inertia_parameters, run.nparticles, run.iterations, arrays.inertia_memory)
            .collect_history();
    result.evaluations = static_cast<long long>(run.nparticles) * run.iterations;
    result.diagnostics = PSODiagnostics(run.workers * run.threads_per_worker, false, false);
    result.diagnostics.evaluations = result.evaluations;
    result.diagnostics.total_s = pso_detail::seconds_between(run.started, pso_detail::Clock::now());
    return result;
}

} //namespace pso_workers
