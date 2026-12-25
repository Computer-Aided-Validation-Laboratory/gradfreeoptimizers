/**
 * @file pso.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Particle swarm optimizer (header).
 *
 * Declares the global-topology swarm, the settings and result structures and the standard PSO
 * routines. Optimization runs in the unit hypercube [0,1]^d; the objective is rescaled to physical
 * bounds by the optimizer.
 *
 * Two ways to evaluate the objective:
 *  1. run_pso        : a C++ objective double f(const double* x, size_t d), evaluated for every
 *                      particle in parallel (OpenMP).
 *  2. run_pso_batch  : a batch objective that gets the whole swarm at once, called once per
 *                      iteration from one thread. This is what the Python binding uses: the swarm
 *                      update runs in C++ (in parallel), Python evaluates the batch.
 *
 * Both share the same swarm update, so for the same seed they visit exactly the same points.
 *
 * Random numbers: one wyrand stream per run, every number at a fixed position (wyrand.hpp,
 * pso_detail::first_draw), so a run is reproducible from its seed alone, on any thread count and
 * with any compiler.
 *
 * Timings, console output and output files live in pso_diagnostics.hpp.
 *
 * @version 0.1
 * @date 2026-11-16
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "wyrand.hpp"
#include "inertia/inertia.hpp"
#include "learning/learning.hpp"
#include "pso_workers_constants.hpp"
#include "pso_diagnostics.hpp"

/**
 * @brief Structure for a Particle Swarm with Global Swarm Topology
 *
 * nparticles and ndims are the number of particles and the problem dimensionality.
 *
 * The swarm's numbers live in one block of memory_size(nparticles, ndims) doubles. The swarm either
 * owns that block (the usual case) or uses memory it is given, e.g. memory shared by several worker
 * processes (pso_workers.hpp).
 *
 * Contains views (std::span) into that block:
 * pos --> Position vectors for all particles. Flattened index = particle_idx * ndims + d
 * vel --> Velocity vectors for all particles. Flattened index = particle_idx * ndims + d
 * pbest_pos --> Best position vectors for all particles. Flattened index = particle_idx * ndims + d
 * pbest_val --> Best function value for each particle. Indexed as particle_idx
 * gbest_pos --> Global best position vector. Indexed as d
 * gbest_val --> Global best value.
 *
 * Contains pointers:
 * x --> Acts as an easy way to go to the first coordinate of a particle without much indexing.
 * v --> Similar to x but for velocity.
 *
 * The owning constructor also initializes the swarm (see pso.cpp): positions uniform on [0, 1),
 * velocities uniform on [-initial_velocity_rate, initial_velocity_rate) and clamped to
 * [-max_velocity_rate, max_velocity_rate], drawn from block 0 of the run's random stream (see
 * pso_detail::first_draw). Personal and global bests start at +infinity.
 *
 * Used extensively in the PSO optimizer to describe the particle swarm state.
 */
struct GBSwarmTopology {
    size_t nparticles;
    size_t ndims;

    //The swarm's numbers if this program owns them. Empty if they are in shared memory.
    std::vector<double> owned_memory;
    //Address of the first number: in owned_memory, or in the shared memory.
    double* memory_start;

    std::span<double> pos;
    std::span<double> vel;
    std::span<double> pbest_pos;
    std::span<double> pbest_val;
    std::span<double> gbest_pos;
    double& gbest_val;

    //Own the memory and initialize the swarm.
    GBSwarmTopology(
        size_t nparticles_,
        size_t ndims_,
        unsigned long long seed,
        double initial_velocity_rate,
        double max_velocity_rate
    );

    //Use the swarm in shared_memory (memory_size doubles) as it is, without initializing it.
    //nullptr: own the memory.
    GBSwarmTopology(size_t nparticles_, size_t ndims_, double* shared_memory)
        : nparticles(nparticles_),
          ndims(ndims_),
          owned_memory(shared_memory ? 0 : memory_size(nparticles_, ndims_)),
          memory_start(shared_memory ? shared_memory : owned_memory.data()),
          pos(memory_start, nparticles_ * ndims_),
          vel(pos.data() + pos.size(), nparticles_ * ndims_),
          pbest_pos(vel.data() + vel.size(), nparticles_ * ndims_),
          pbest_val(pbest_pos.data() + pbest_pos.size(), nparticles_),
          gbest_pos(memory_start + global_best_offset(nparticles_, ndims_), ndims_),
          gbest_val(*(gbest_pos.data() + gbest_pos.size())){
    }

    //The views point into this swarm's own memory, so it must not be copied.
    GBSwarmTopology(const GBSwarmTopology&) = delete;
    GBSwarmTopology& operator=(const GBSwarmTopology&) = delete;

    //Where the global best starts. Every worker reads it all the time, so it gets cache lines of
    //its own: otherwise every write to a neighbouring pbest_val would force all of them to fetch it
    //again.
    static size_t global_best_offset(size_t nparticles_, size_t ndims_){
        return pso_workers::round_to_cache_line((3 * ndims_ + 1) * nparticles_);
    }

    //Number of doubles the swarm needs.
    static size_t memory_size(size_t nparticles_, size_t ndims_){
        return global_best_offset(nparticles_, ndims_)
            + pso_workers::round_to_cache_line(ndims_ + 1);
    }

    //Draw the initial positions and velocities, and reset the bests to +infinity.
    void initialize(
        unsigned long long seed,
        double initial_velocity_rate,
        double max_velocity_rate
    );

    double* x(size_t particle_idx){
        return &pos[particle_idx * ndims];
    }
    double* v(size_t particle_idx){
        return &vel[particle_idx * ndims];
    }
};


/**
 * @brief How the particle loop runs.
 *
 * Serial      : one thread, no OpenMP team is started. The default: since the particle update is
 *               cheap, this is the fastest choice unless evaluating the swarm is expensive.
 * CpuParallel : the particle loop runs on several threads (OpenMP), see PSOSettings::threads. Pays
 *               off when evaluating one iteration's swarm in C++ costs well over the OpenMP
 *               start-up (tens of microseconds).
 *
 * Results never depend on the backend or the thread count.
 */
enum class PSOBackend {
    Serial,
    CpuParallel,
};


/**
 * @brief Settings for one PSO run.
 *
 * Every field has a default, so only the ones you care about need setting, e.g.
 *      PSOSettings settings;
 *      settings.iterations = 500;
 *      settings.verbose = true;
 *
 * The defaults reproduce the original optimizer (v0.1) exactly.
 */
struct PSOSettings {
    int iterations {100};   //Iterations to run the loop for.
    size_t particles {20};  //Number of particles.
    //Inertia term: a number for a constant one, or a method that changes it during the run
    //(inertia/inertia.hpp). Default is 0.729 to ensure stability (Clerc-Kennedy).
    InertiaSettings inertia {};
    //Which bests a particle is pulled towards (learning/learning.hpp). Default is its own and the
    //global best.
    LearningSettings learning {};
    //Acceleration (Cognitive Influence) term: the pull towards what the particle learns from.
    //Defaults to 1.49445 (stability).
    double acceleration1 {1.49445};
    //Acceleration (Social Influence) term. Defaults to 1.49445 (stability). Must stay at its
    //default if the learning method has no social pull.
    double acceleration2 {1.49445};
    //Velocity clamp, as a fraction of the domain width (unit hypercube). Same meaning as pymoo's
    //max_velocity_rate.
    double max_velocity_rate {0.15};
    //Initial velocities are uniform in [-rate, rate] (unit hypercube), then clamped. 0 starts the
    //swarm at rest.
    double initial_velocity_rate {0.02};
    //Seed: the whole run is one wyrand stream started from it (see pso_detail::first_draw).
    unsigned long long seed {42};
    //Ignore lo/hi and optimize purely in the unit hypercube.
    bool default_bounds {false};
    //Serial (one thread) or CpuParallel (OpenMP particle loop).
    PSOBackend backend {PSOBackend::Serial};
    //CpuParallel only: number of threads. Empty = all cores. Must stay empty for Serial.
    std::optional<int> threads {};

    //Console output.

    //Start/end summary and a line every verbose_interval iterations.
    bool verbose {false};
    int verbose_interval {1};  //Print every this many iterations when verbose.
    bool diagnostics {false};  //Time every section of the loop and print a breakdown.
    //Print a diagnostics line every this many iterations. 0 = about 10 lines per run.
    int diagnostics_interval {0};

    //Files. Everything goes in <run_dir>/<optimizer_dir>/. An empty run_dir means the current
    //folder.
    std::string run_dir {""};                 //Run folder the optimizer folder is created in.
    std::string optimizer_dir {"optimizer"};  //Name of the optimizer folder inside run_dir.
    //Save the global best value of every iteration to loss.csv (columns: iteration, f).
    bool save_loss {false};
    //Save every particle of every iteration to history.csv (iteration, particle, x0 ... x{d-1}, f)
    //and the bounds to domain.csv (dim, lo, hi). Any d. The file has n * iterations rows of d + 3
    //values: slow and large for big runs.
    bool save_history {false};
};


/**
 * @brief Result from PSO
 *
 * Contains an array to store the minima locations and the smallest obtained functional value.
 */
struct PSOResult {
    std::vector<double> best_pos;      //Best position in PHYSICAL coordinates.
    double best_val;                   //Objective value at best_pos.
    std::vector<double> loss_history;  //Global best value after every iteration.
    //Inertia weight of every iteration (NaN for iteration 0, which uses none). Empty if every
    //particle has its own.
    std::optional<std::vector<double>> inertia_history;
    long long evaluations {0};   //Number of objective evaluations.
    PSODiagnostics diagnostics;  //Timings of the run.
};


/**
 * @brief Called once per iteration (after the global best update) with the iteration number.
 *
 * Optional. The Python binding uses it to check for Ctrl+C during long C++ runs. Throwing from it
 * stops the run.
 */
using PSOIterationHook = std::function<void(int)>;


//---------------------------------------------------------------------------
//INTERNALS. Shared by run_pso and run_pso_batch, not meant to be called directly.
namespace pso_detail {

//Number of threads the particle loop runs on: 1 for Serial, the requested count or all cores for
//CpuParallel. Without OpenMP every run is serial.
inline int resolve_threads(const PSOSettings& settings){
#ifdef _OPENMP
    if(settings.backend == PSOBackend::Serial){
        return 1;
    }
    return settings.threads.value_or(omp_get_max_threads());
#else
    (void)settings;
    return 1;
#endif
}

/**
 * @brief Position of a particle's first random number of a block in the run's single wyrand stream.
 *
 * Block 0 initializes the swarm (per dimension: position, velocity), block i + 1 is iteration i
 * (per dimension: r1, r2). Every (block, particle) pair owns one cell of 2 ndims numbers
 * (wyrand::calc_cell). So a particle's random numbers never depend on n_particles or iterations,
 * and the run can be recreated from the seed alone, in any order and on any thread.
 *
 * There is no limit on the size of a run. In extremely long ones the positions run on into the part
 * of the stream that the inertia weight uses, and after 2^64 they start again at 0. Some numbers
 * are then used twice, but the arithmetic is the same on every machine, so the run stays
 * reproducible.
 */
inline std::uint64_t first_draw(
    size_t ndims,
    std::uint64_t block,
    size_t particle_idx
){
    return 2 * static_cast<std::uint64_t>(ndims) * wyrand::calc_cell(block, particle_idx);
}


//THE SLOTS OF THE VELOCITY UPDATE: where a particle is pulled to, one coordinate at a time. A
//learning method fills the first slot (what the particle learns from) and the second one (its
//social pull), see update_particle. A new one only needs get_target(d), the coordinate of its
//target in dimension d.

/**
 * @brief The particle's own personal best.
 */
struct OwnBest {
    const double* best;  //The particle's row in pbest_pos.
    double get_target(size_t d) const {
        return best[d];
    }
};

/**
 * @brief The global best.
 */
struct GlobalBest {
    const double* best;
    double get_target(size_t d) const {
        return best[d];
    }
};

/**
 * @brief The personal best of another particle in every dimension (its exemplars, see
 * LearningState).
 *
 * The usual flattened index, particle * ndims + d, but the particle is the exemplar for this
 * dimension. So the row can change with every d, while + d always keeps the same dimension:
 *      ndims = 4, exemplars = 2 5 2 0
 *      pbest_pos[2 * 4 + 0], [5 * 4 + 1], [2 * 4 + 2], [0 * 4 + 3]
 */
struct MixedBests {
    const double* pbest_pos;         //The personal bests of the whole swarm.
    const std::uint32_t* exemplars;  //The particle's row in LearningState::exemplars.
    size_t ndims;
    double get_target(size_t d) const {
        return pbest_pos[exemplars[d] * ndims + d];
    }
};

/**
 * @brief Nothing: the slot stays empty, and its random number is not drawn.
 */
struct NoPull {};


/**
 * @brief Velocity and position update of one particle mapped to physical coordinates.
 *
 * This is the main update function, the same for every learning method. The compiler builds one
 * version of it for every combination of slots that update_particle uses, so an empty slot costs
 * nothing.
 * inertia_weight belongs to this particle and iteration (InertiaState::get_inertia_weight). r1 and
 * r2 are read straight from the run's random stream at fixed positions, so no generator is built
 * and any thread can move any particle.
 *
 * @param learned What the particle learns from, scaled by acceleration1.
 * @param social Its social pull, scaled by acceleration2.
 */
template <typename Learned, typename Social>
inline void move_particle(
    GBSwarmTopology& swarm_state,
    size_t particle_idx,
    int iteration,
    double inertia_weight,
    const PSOSettings& settings,
    const std::vector<double>& search_lo,
    const std::vector<double>& search_hi,
    double* xphys,
    const Learned learned,
    const Social social
){

    const size_t ndims {swarm_state.ndims};
    const double vmax {settings.max_velocity_rate};

    //This particle's random numbers in this iteration: its cell in block iteration + 1 of the
    //stream, two per dimension.
    const std::uint64_t start {wyrand::stream_start(settings.seed)};
    const std::uint64_t first {
        first_draw(ndims, static_cast<std::uint64_t>(iteration) + 1, particle_idx)
    };

    for(size_t d = 0; d < ndims; ++d){
        const size_t index {particle_idx * ndims + d};
        double& pos {swarm_state.pos[index]};
        double& vel {swarm_state.vel[index]};

        //Velocity update and clamp. Skipped on iteration 0 as a slight burn in: the swarm first
        //moves with its initial velocity, which the constructor has already clamped.
        if(iteration != 0){
            const double r1 {wyrand::draw_unit(start, first + 2 * d)};
            const double cognitive_influence {learned.get_target(d) - pos};

            vel = (inertia_weight * vel)                                //Inertia Term.
                + (settings.acceleration1 * r1 * cognitive_influence);  //Cognitive Influence Term.
            if constexpr(!std::is_same_v<Social, NoPull>){
                const double r2 {wyrand::draw_unit(start, first + 2 * d + 1)};
                const double social_influence {social.get_target(d) - pos};
                //Social Influence Term.
                vel = vel + (settings.acceleration2 * r2 * social_influence);
            }
            vel = std::clamp(vel, -vmax, vmax);
        }

        //Particle Position Update
        pos = pos + vel;

        //Boundary pass: a particle that leaves the unit hypercube is put on the wall and its
        //velocity flips.
        if(pos < 0.0){
            pos = 0.0;
            vel = -vel;
        }
        else if(pos > 1.0){
            pos = 1.0;
            vel = -vel;
        }
    }

    //Map to physical coordinates for the objective.
    const double* pos_ptr {swarm_state.x(particle_idx)};
    for(size_t d = 0; d < ndims; ++d){
        xphys[d] = search_lo[d] + pos_ptr[d] * (search_hi[d] - search_lo[d]);
    }
}


/**
 * @brief Move one particle with the run's learning method: decides what goes into the slots of
 * move_particle.
 *
 * The method is checked once per particle, not in every dimension. A new method, hybrid or topology
 * is a new case here.
 */
inline void update_particle(
    GBSwarmTopology& swarm_state,
    LearningState& learning_state,
    size_t particle_idx,
    int iteration,
    double inertia_weight,
    const PSOSettings& settings,
    const std::vector<double>& search_lo,
    const std::vector<double>& search_hi,
    double* xphys
){

    const size_t row {particle_idx * swarm_state.ndims};
    auto move = [&](auto learned, auto social){
        move_particle(
            swarm_state,
            particle_idx,
            iteration,
            inertia_weight,
            settings,
            search_lo,
            search_hi,
            xphys,
            learned,
            social
        );
    };

    switch(learning_state.parameters.method){
        case LearningMethod::Standard:
            move(OwnBest{&swarm_state.pbest_pos[row]}, GlobalBest{swarm_state.gbest_pos.data()});
            break;
        case LearningMethod::Comprehensive:
            learning_state.refresh_exemplars(
                particle_idx,
                iteration,
                swarm_state.pbest_val,
                wyrand::stream_start(settings.seed)
            );
            move(
                MixedBests{
                    swarm_state.pbest_pos.data(),
                    &learning_state.exemplars[row],
                    swarm_state.ndims
                },
                NoPull{}
            );
            break;
    }
}

/**
 * @brief Compute Local Best for one particle.
 *
 * @return Whether it improved.
 */
inline bool update_personal_best(
    GBSwarmTopology& swarm_state,
    size_t particle_idx,
    double f_val
){
    if(!(f_val < swarm_state.pbest_val[particle_idx])){
        return false;
    }
    swarm_state.pbest_val[particle_idx] = f_val;
    const double* pos_ptr {swarm_state.x(particle_idx)};
    std::copy(
        pos_ptr,
        pos_ptr + swarm_state.ndims,
        &swarm_state.pbest_pos[particle_idx * swarm_state.ndims]
    );
    return true;
}

/**
 * @brief Everything that happens with the value of an evaluated particle: the inertia method, if it
 * uses values, then the personal best.
 *
 * Only touches this particle's data and the caller's own successes counter (see
 * InertiaState::record_value). If other particles may still be reading this personal best, it is
 * left for update_personal_bests.
 */
inline void record_evaluation(
    GBSwarmTopology& swarm_state,
    InertiaState& inertia_state,
    const LearningState& learning_state,
    size_t particle_idx,
    double f_val,
    size_t& successes
){
    if(inertia_state.uses_values){
        inertia_state.record_value(
            particle_idx,
            f_val,
            swarm_state.pbest_val[particle_idx],
            successes
        );
    }
    if(!learning_state.reads_other_bests){
        update_personal_best(swarm_state, particle_idx, f_val);
    }
}

/**
 * @brief Update every personal best (serial), for learning methods whose particles read the bests
 * of others.
 *
 * Runs once every particle has moved and is evaluated. The improved positions are still in pos.
 *
 * @param fvals This iteration's value of every particle.
 */
inline void update_personal_bests(
    GBSwarmTopology& swarm_state,
    LearningState& learning_state,
    std::span<const double> fvals
){
    for(size_t particle_idx = 0; particle_idx < swarm_state.nparticles; ++particle_idx){
        const bool improved {update_personal_best(swarm_state, particle_idx, fvals[particle_idx])};
        learning_state.record_result(particle_idx, improved);
    }
}

/**
 * @brief Check for global best (serial, after every particle of the iteration is done).
 */
inline void update_global_best(GBSwarmTopology& swarm_state){
    const size_t ndims {swarm_state.ndims};

    //Loop over all particles, check personal best to current gbest, and update if necessary.
    for(size_t particle_idx = 0; particle_idx < swarm_state.nparticles; ++particle_idx){
        if(swarm_state.pbest_val[particle_idx] < swarm_state.gbest_val){
            swarm_state.gbest_val = swarm_state.pbest_val[particle_idx];
            const double* best {&swarm_state.pbest_pos[particle_idx * ndims]};
            std::copy(best, best + ndims, swarm_state.gbest_pos.begin());
        }
    }
}

/**
 * @brief Validate the inputs and build the bounds used by the optimizer.
 */
inline void validate_and_build_bounds(
    size_t ndims,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    const PSOSettings& settings,
    std::vector<double>& search_lo,
    std::vector<double>& search_hi
){

    //Some control flows for the input.
    if(settings.particles == 0 || ndims == 0){
        throw std::invalid_argument("Number of particles and dimensions must not be 0!");
    }
    if(settings.iterations < 0){
        throw std::invalid_argument("Iterations must not be negative!");
    }
    if(!(settings.max_velocity_rate > 0.0)){
        throw std::invalid_argument("max_velocity_rate must be greater than 0!");
    }
    if(!(settings.initial_velocity_rate >= 0.0)){
        throw std::invalid_argument("initial_velocity_rate must not be negative!");
    }
    if(settings.backend == PSOBackend::Serial && settings.threads){
        throw std::invalid_argument("threads only applies to the CpuParallel backend!");
    }
    if(settings.threads && *settings.threads < 1){
        throw std::invalid_argument("threads must be at least 1 (leave it empty for all cores)!");
    }
    if(settings.verbose_interval < 1){
        throw std::invalid_argument("verbose_interval must be at least 1!");
    }
    if(settings.diagnostics_interval < 0){
        throw std::invalid_argument("diagnostics_interval must not be negative!");
    }
    if(settings.optimizer_dir.empty() && (settings.save_loss || settings.save_history)){
        throw std::invalid_argument("optimizer_dir must not be empty when saving files!");
    }

    //What the learning method needs.
    const LearningMethodInfo& learning {get_learning_info(settings.learning.method)};
    if(settings.particles < learning.min_particles){
        throw std::invalid_argument(
            "Learning method '" + learning.name + "' needs at least "
            + std::to_string(learning.min_particles) + " particles!"
        );
    }
    if(!learning.has_social_pull && settings.acceleration2 != PSOSettings{}.acceleration2){
        throw std::invalid_argument(
            "Learning method '" + learning.name
            + "' has no social pull, so it does not use acceleration2! Its factor is acceleration1."
        );
    }

    //The bounds used in this optimizer: the unit hypercube, overwritten with the user's bounds.
    search_lo.assign(ndims, 0.0);
    search_hi.assign(ndims, 1.0);
    if(!settings.default_bounds){

        //Size mismatch arguments.
        if(lo.size() != ndims || hi.size() != ndims){
            throw std::invalid_argument("Lower bound and upper bound arrays must have d entries");
        }

        //Ensure that lower bounds are actually lower than higher bounds (and are real numbers).
        for(size_t d = 0; d < ndims; ++d){
            if(!std::isfinite(lo[d]) || !std::isfinite(hi[d])){
                throw std::invalid_argument("Bounds must be finite numbers!");
            }
            if(!(lo[d] < hi[d])){
                throw std::invalid_argument(
                    "Need the lower bound to be smaller than the higher bound!"
                );
            }
        }
        search_lo = lo;
        search_hi = hi;
    }
}


/**
 * @brief The PSO loop shared by both evaluation modes.
 *
 * Batch == false: objective is a C++ objective double(const double* x, size_t d). The particle
 *                 update and the objective run together in one parallel loop.
 * Batch == true : objective is double(const double* X, size_t n, size_t d, double* f). It fills
 *                 f[0..n) for the n x d row-major positions in X and returns the seconds spent
 *                 inside the objective itself (or a negative number if it did not measure it). It
 *                 is called from one thread, outside any parallel region.
 *
 * Timings, console output and files are handled by the functions in pso_diagnostics.hpp.
 */
template <bool Batch, typename Objective>
PSOResult run_engine(
    Objective& objective,
    size_t ndims,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    const PSOSettings& settings,
    const PSOIterationHook& on_iteration
){

    const auto run_start {Clock::now()};

    std::vector<double> search_lo, search_hi;
    validate_and_build_bounds(ndims, lo, hi, settings, search_lo, search_hi);

    const size_t nparticles {settings.particles};
    const int iterations {settings.iterations};
    const int threads {resolve_threads(settings)};
    const bool print_diagnostics {settings.diagnostics};
    const bool talk {settings.verbose || settings.diagnostics};
    const int diagnostics_interval {
        settings.diagnostics_interval > 0 ? settings.diagnostics_interval
                                          : std::max(1, iterations / 10)
    };

    //Timings of the whole run, and of the current diagnostics window (reset every
    //diagnostics_interval iterations).
    PSODiagnostics stats(threads, Batch, print_diagnostics);
    PSODiagnostics window(threads, Batch, print_diagnostics);
    int window_start {0};

    //Create and initialize the particle swarm.
    GBSwarmTopology swarm_state(
        nparticles,
        ndims,
        settings.seed,
        settings.initial_velocity_rate,
        settings.max_velocity_rate
    );

    //Inertia weights. Most methods are already completely calculated here.
    InertiaState inertia_state(resolve_inertia(settings.inertia), nparticles, iterations, nullptr);
    inertia_state.initialize(settings.seed);

    //What the learning method remembers: for CLPSO, the particles that each one follows. Nothing
    //for the standard method.
    LearningState learning_state(resolve_learning(settings.learning), nparticles, ndims, nullptr);
    learning_state.initialize();

    //Physical coordinates of every particle (row-major, nparticles x ndims) and their objective
    //values. Allocated once, each particle only ever touches its own row, so this is thread safe.
    std::vector<double> xphys(nparticles * ndims);
    std::vector<double> fvals(nparticles);

    //Loss history: the global best value after every iteration.
    PSOResult result;
    result.loss_history.reserve(static_cast<size_t>(iterations));

    //All optimizer files go in <run_dir>/<optimizer_dir>/, so they sit next to the rest of the
    //run's data. The particle history (any dimension) is opt-in: it writes nparticles * iterations
    //rows.
    const std::filesystem::path output_folder {
        std::filesystem::path(settings.run_dir) / settings.optimizer_dir
    };
    const bool track_history {settings.save_history};
    std::ofstream history_file;
    if(track_history){
        history_file = open_history_file(output_folder, ndims);
        write_domain_csv(output_folder, search_lo, search_hi);
    }

    if(talk){
        print_start_banner(settings, ndims, threads, Batch, output_folder);
    }

    stats.setup_s = seconds_between(run_start, Clock::now());

    //Iteration Loop.
    for(int iteration = 0; iteration < iterations; ++iteration){
        const auto iter_start {Clock::now()};
        IterationTimes times;
        //Particles that improved their personal best. Only counted if the inertia method needs it.
        size_t successes {0};

        if constexpr(!Batch){
            //Particles are independent within an iteration, so they are evaluated in parallel.
            //Static scheduling is being used here for some more robustness. Each thread gets one
            //block of neighbouring particles, because neighbours share cache lines.
            double update_acc {0.0}, objective_acc {0.0};
            #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1) \
                reduction(+:update_acc, objective_acc, successes)
            for(size_t particle_idx = 0; particle_idx < nparticles; ++particle_idx){
                double* x {&xphys[particle_idx * ndims]};
                const double inertia_weight {
                    inertia_state.get_inertia_weight(particle_idx, iteration)
                };
                if(print_diagnostics){
                    const auto t0 {Clock::now()};
                    update_particle(
                        swarm_state,
                        learning_state,
                        particle_idx,
                        iteration,
                        inertia_weight,
                        settings,
                        search_lo,
                        search_hi,
                        x
                    );
                    const auto t1 {Clock::now()};
                    const double f_val {objective(static_cast<const double*>(x), ndims)};
                    const auto t2 {Clock::now()};
                    fvals[particle_idx] = f_val;
                    record_evaluation(
                        swarm_state,
                        inertia_state,
                        learning_state,
                        particle_idx,
                        f_val,
                        successes
                    );
                    update_acc += seconds_between(t0, t1) + seconds_between(t2, Clock::now());
                    objective_acc += seconds_between(t1, t2);
                }
                else{
                    update_particle(
                        swarm_state,
                        learning_state,
                        particle_idx,
                        iteration,
                        inertia_weight,
                        settings,
                        search_lo,
                        search_hi,
                        x
                    );
                    const double f_val {objective(static_cast<const double*>(x), ndims)};
                    fvals[particle_idx] = f_val;
                    record_evaluation(
                        swarm_state,
                        inertia_state,
                        learning_state,
                        particle_idx,
                        f_val,
                        successes
                    );
                }
            }
            times.swarm_s = seconds_between(iter_start, Clock::now());
            times.update_s = update_acc;
            times.objective_s = objective_acc;
        }
        else{
            //Move every particle in parallel, then hand the whole swarm to the batch objective in
            //one call.
            #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
            for(size_t particle_idx = 0; particle_idx < nparticles; ++particle_idx){
                const double inertia_weight {
                    inertia_state.get_inertia_weight(particle_idx, iteration)
                };
                update_particle(
                    swarm_state,
                    learning_state,
                    particle_idx,
                    iteration,
                    inertia_weight,
                    settings,
                    search_lo,
                    search_hi,
                    &xphys[particle_idx * ndims]
                );
            }
            const auto t_moved {Clock::now()};
            times.swarm_s = seconds_between(iter_start, t_moved);
            times.update_s = times.swarm_s;

            const double inner {
                objective(static_cast<const double*>(xphys.data()), nparticles, ndims, fvals.data())
            };
            const auto t_evaluated {Clock::now()};
            times.evaluate_s = seconds_between(t_moved, t_evaluated);
            times.objective_s = inner >= 0.0 ? inner : times.evaluate_s;

            for(size_t particle_idx = 0; particle_idx < nparticles; ++particle_idx){
                record_evaluation(
                    swarm_state,
                    inertia_state,
                    learning_state,
                    particle_idx,
                    fvals[particle_idx],
                    successes
                );
            }
        }

        //The personal bests, if they had to wait until every particle was done. Then check for
        //global best, and calculate the next iteration's inertia weights if they depend on the
        //swarm.
        const auto t_best {Clock::now()};
        if(learning_state.reads_other_bests){
            update_personal_bests(swarm_state, learning_state, fvals);
        }
        update_global_best(swarm_state);
        inertia_state.finish_iteration(
            iteration,
            swarm_state.pbest_val,
            swarm_state.gbest_val,
            successes
        );
        result.loss_history.push_back(swarm_state.gbest_val);
        const auto t_output {Clock::now()};
        times.best_s = seconds_between(t_best, t_output);
        if constexpr(Batch){
            //The personal best loop above also counts as best bookkeeping.
            times.best_s += seconds_between(iter_start, t_best) - times.swarm_s - times.evaluate_s;
        }

        //Output of this iteration: history rows (physical coordinates, exactly what was evaluated)
        //and the progress line (iteration 0 is the burn in).
        if(track_history){
            append_history(history_file, iteration, xphys, fvals, ndims);
        }
        const double elapsed_ms {1000.0 * seconds_between(iter_start, Clock::now())};
        if(settings.verbose && iteration > 0
           && (iteration % settings.verbose_interval == 0 || iteration == iterations - 1)){
            print_iteration_line(iteration, swarm_state.gbest_val, elapsed_ms);
        }

        //Accumulate the timings.
        times.output_s = seconds_between(t_output, Clock::now());
        add_iteration(stats, times, nparticles);
        add_iteration(window, times, nparticles);

        //Diagnostics line every diagnostics_interval iterations (and at the end).
        if(print_diagnostics
           && ((iteration + 1) % diagnostics_interval == 0 || iteration == iterations - 1)){
            const auto t_diag {Clock::now()};
            print_diagnostics_window(window, window_start, iteration, swarm_state.gbest_val);
            window.reset_times();
            window_start = iteration + 1;
            stats.output_s += seconds_between(t_diag, Clock::now());
        }

        if(on_iteration){
            on_iteration(iteration);
        }
    }

    //Close the history and write the loss history.
    const auto t_files {Clock::now()};
    if(track_history){
        history_file.close();
    }
    if(settings.save_loss){
        const std::filesystem::path loss_file {write_loss_csv(output_folder, result.loss_history)};
        if(talk){
            print_saved_file("loss history", loss_file);
        }
    }
    if(track_history && talk){
        print_saved_file("particle history", output_folder / HISTORY_FILENAME);
    }
    stats.output_s += seconds_between(t_files, Clock::now());

    //Return the best point in physical coordinates.
    result.best_val = swarm_state.gbest_val;
    result.best_pos.resize(ndims);
    for(size_t d = 0; d < ndims; ++d){
        result.best_pos[d] =
            search_lo[d] + swarm_state.gbest_pos[d] * (search_hi[d] - search_lo[d]);
    }
    result.inertia_history = inertia_state.collect_history();
    result.evaluations = stats.evaluations;
    stats.total_s = seconds_between(run_start, Clock::now());

    if(talk){
        print_end_summary(result.best_val, result.best_pos, result.evaluations, stats.total_s);
    }
    if(print_diagnostics){
        print_diagnostics_table(stats, iterations);
    }

    result.diagnostics = stats;
    return result;
}

} //namespace pso_detail


/**
 * @brief Standard Particle Swarm Optimizer (C++ objective, parallel evaluation).
 *
 * This function runs a standard particle swarm optimization on an input loss function.
 * Every particle is moved and evaluated in parallel (OpenMP), so the objective must be thread safe.
 *
 * @tparam ObjectiveFunction Anything callable as double f(const double* x, size_t d): a function, a
 * lambda, or an example problem (see exampleProblems/).
 * @param f Input objective function. Gets the position in PHYSICAL coordinates.
 * @param ndims Number of dimensions.
 * @param lo Array for lower bounds. (These should be physical for proper resizing)
 * @param hi Array for upper bounds. (Should be physical for proper resizing)
 * @param settings Iterations, particles, coefficients, output... (see PSOSettings, every field has
 * a default).
 * @param on_iteration Optional hook called after every iteration.
 * @return PSOResult
 */
template <typename ObjectiveFunction>
PSOResult run_pso(
    ObjectiveFunction f,
    size_t ndims,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    const PSOSettings& settings = PSOSettings{},
    const PSOIterationHook& on_iteration = {}
){
    return pso_detail::run_engine<false>(f, ndims, lo, hi, settings, on_iteration);
}


/**
 * @brief Standard Particle Swarm Optimizer (batch objective, one call per iteration).
 *
 * The particle update still runs in parallel, but the objective is called once per iteration with
 * the whole swarm, from the calling thread and outside any parallel region. This is the mode for
 * objectives that are not thread safe or that evaluate many points at once more efficiently (e.g.
 * vectorized Python/numpy code).
 *
 * @tparam BatchObjective Callable as double f(const double* X, size_t n, size_t d, double* out).
 *                        X holds n positions (row-major, n x d, PHYSICAL coordinates), out must be
 *                        filled with the n values. Return the seconds spent inside the objective
 *                        itself, or a negative number if not measured.
 */
template <typename BatchObjective>
PSOResult run_pso_batch(
    BatchObjective f,
    size_t ndims,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    const PSOSettings& settings = PSOSettings{},
    const PSOIterationHook& on_iteration = {}
){
    return pso_detail::run_engine<true>(f, ndims, lo, hi, settings, on_iteration);
}


/**
 * @brief Standard Particle Swarm Optimizer, original (v0.1) call signature.
 *
 * Kept so existing code still compiles. It forwards to run_pso, see PSOSettings for what every
 * argument means.
 *
 * @param optimizer_name Run folder the optimizer files are saved in (inside its optimizer/
 *                       subfolder). history.csv (every particle of every iteration) and domain.csv
 *                       (the bounds) are also saved when this is set. If empty, only the loss
 *                       history is saved, to ./optimizer/.
 * @param loss_history Save the global best value of every iteration to
 * <optimizer_name>/optimizer/loss.csv (columns: iteration, f).
 * @return PSOResult
 */
template <typename ObjectiveFunction>
PSOResult spsoptimzer(
    ObjectiveFunction f,
    int it,
    size_t n,
    size_t d,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    bool default_bounds,
    double inertia = 0.729,
    double acceleration1 = 1.49445,
    double acceleration2 = 1.49445,
    unsigned long long seed = 42,
    bool verbose = true,
    const std::string& optimizer_name = "",
    bool loss_history = false
){
    PSOSettings settings;
    settings.iterations = it;
    settings.particles = n;
    settings.default_bounds = default_bounds;
    settings.inertia = inertia;
    settings.acceleration1 = acceleration1;
    settings.acceleration2 = acceleration2;
    settings.seed = seed;
    settings.verbose = verbose;
    settings.run_dir = optimizer_name;
    settings.save_history = !optimizer_name.empty();
    settings.save_loss = loss_history;
    settings.backend = PSOBackend::CpuParallel;  //The original optimizer always ran on all cores.
    return run_pso(f, d, lo, hi, settings);
}
