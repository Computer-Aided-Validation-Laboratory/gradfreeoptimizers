/**
 * @file pso.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Particle swarm optimizer (PSO): swarm, settings, result and the optimization loop.
 *
 * Entry points:
 *  - run_pso        : for a C++ objective that evaluates one point. Particles can be evaluated on
 *                     several threads.
 *  - run_pso_batch  : for an objective that evaluates the whole swarm in one call. Used by the
 *                     Python binding.
 *
 * Both run the same loop (pso_detail::run_engine) and visit the same points for the same seed.
 *
 * Coordinates: the swarm moves in the unit hypercube [0, 1]^d. Positions are mapped to the user's
 * bounds ("physical coordinates") before the objective is called, and in all results and output
 * files.
 *
 * Random numbers: r1 and r2 of the velocity update are drawn separately for every particle AND
 * every dimension. Some PSO variants draw them only once per particle and use them in all
 * dimensions.
 *
 * Reproducibility: a run depends only on its settings and seed, not on the number of threads.
 *
 * Related files:
 *  - inertia/inertia.hpp    : inertia weight methods.
 *  - learning/learning.hpp  : which best positions a particle is pulled towards.
 *  - wyrand.hpp             : random numbers.
 *  - pso_diagnostics.hpp    : timings, console output and output files.
 *  - pso_workers.hpp        : the same algorithm on several processes.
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
#include <iostream>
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
#include "learning/dimensional.hpp"
#include "distributions.hpp"
#include "pso_workers_constants.hpp"
#include "pso_diagnostics.hpp"

/**
 * @brief State of a particle swarm with a global best (one best position shared by all particles).
 *
 * All values are stored in one contiguous block of memory_size(nparticles, ndims) doubles, and the
 * members below are views into it. The block is either owned by this object or provided by the
 * caller, which lets several processes work on the same swarm in shared memory.
 *
 * Positions and velocities are in unit hypercube coordinates.
 */
struct GBSwarmTopology {
    size_t nparticles;  //Number of particles.
    size_t ndims;       //Number of dimensions of the problem.

    std::vector<double> owned_memory;  //The block, if owned by this object. Otherwise empty.
    double* memory_start;              //First element of the block.

    //Per particle and dimension, indexed as particle_idx * ndims + d.
    std::span<double> pos;        //Current positions.
    std::span<double> vel;        //Current velocities.
    std::span<double> pbest_pos;  //Best position found by each particle.
    //Per particle, indexed as particle_idx.
    std::span<double> pbest_val;  //Objective value at each particle's best position.
    //For the whole swarm.
    std::span<double> gbest_pos;  //Best position found by any particle, indexed as d.
    double& gbest_val;            //Objective value at gbest_pos.

    /**
     * @brief Create a swarm that owns its memory, and initialize it.
     *
     * See initialize for the parameters.
     */
    GBSwarmTopology(
        size_t nparticles_,
        size_t ndims_,
        unsigned long long seed,
        double initial_velocity_rate,
        double max_velocity_rate
    );

    /**
     * @brief Create a swarm without initializing its values.
     *
     * @param shared_memory Existing block of memory_size(nparticles_, ndims_) doubles. It must
     *                      outlive this object. If nullptr, the swarm allocates its own block.
     */
    GBSwarmTopology(size_t nparticles_, size_t ndims_, double* shared_memory)
        : nparticles(nparticles_),
          ndims(ndims_),
          owned_memory(shared_memory ? 0 : memory_size(nparticles_, ndims_)),
          memory_start(shared_memory ? shared_memory : owned_memory.data()),
          //Place the arrays one after another in the block.
          pos(memory_start, nparticles_ * ndims_),
          vel(pos.data() + pos.size(), nparticles_ * ndims_),
          pbest_pos(vel.data() + vel.size(), nparticles_ * ndims_),
          pbest_val(pbest_pos.data() + pbest_pos.size(), nparticles_),
          gbest_pos(memory_start + global_best_offset(nparticles_, ndims_), ndims_),
          gbest_val(*(gbest_pos.data() + gbest_pos.size())){
    }

    //Not copyable: the views of a copy would still point into the original's memory.
    GBSwarmTopology(const GBSwarmTopology&) = delete;
    GBSwarmTopology& operator=(const GBSwarmTopology&) = delete;

    /**
     * @brief Index of the global best in the block.
     *
     * The global best starts on a new cache line. It is read for every particle, and sharing a line
     * with pbest_val, which other threads write to, would slow those reads down (false sharing).
     */
    static size_t global_best_offset(size_t nparticles_, size_t ndims_){
        //Before it: pos, vel and pbest_pos (ndims values each) and pbest_val (one) per particle.
        return pso_workers::round_to_cache_line((3 * ndims_ + 1) * nparticles_);
    }

    /**
     * @brief Number of doubles needed to store a swarm of this size.
     */
    static size_t memory_size(size_t nparticles_, size_t ndims_){
        //The last part holds gbest_pos (ndims values) and gbest_val (one).
        return global_best_offset(nparticles_, ndims_)
            + pso_workers::round_to_cache_line(ndims_ + 1);
    }

    /**
     * @brief Draw random initial positions and velocities, and reset the best values to +infinity.
     *
     * Positions are uniform on [0, 1).
     *
     * @param seed Seed of the run.
     * @param initial_velocity_rate Velocities are uniform on [-rate, rate).
     * @param max_velocity_rate Limit that the initial velocities are clamped to.
     */
    void initialize(
        unsigned long long seed,
        double initial_velocity_rate,
        double max_velocity_rate
    );

    /**
     * @brief Pointer to the position of a particle (ndims values).
     */
    double* x(size_t particle_idx){
        return &pos[particle_idx * ndims];
    }

    /**
     * @brief Pointer to the velocity of a particle (ndims values).
     */
    double* v(size_t particle_idx){
        return &vel[particle_idx * ndims];
    }
};


/**
 * @brief How the loop over the particles is executed. Does not affect the results.
 */
enum class PSOBackend {
    //One thread. Fastest for cheap objectives, where starting threads costs more than it saves.
    Serial,
    //Several OpenMP threads, see PSOSettings::threads. Worthwhile once evaluating the whole swarm
    //takes clearly longer than starting the threads (tens of microseconds per iteration).
    CpuParallel,
};


/**
 * @brief Settings of a PSO run.
 *
 * Every field has a default, so only the ones that differ need to be set:
 *      PSOSettings settings;
 *      settings.iterations = 500;
 *      settings.verbose = true;
 *
 * The default coefficients (inertia weight 0.729, accelerations 1.49445) are the constriction
 * values of Clerc and Kennedy, which keep the swarm from diverging.
 *
 * Velocities are given as a fraction of the domain width per iteration.
 */
struct PSOSettings {
    int iterations {100};   //Number of iterations.
    size_t particles {20};  //Number of particles.

    //Algorithm.

    //Inertia weight: a number, or a method that varies it during the run (inertia/inertia.hpp).
    InertiaSettings inertia {};
    //Which best positions a particle is pulled towards (learning/learning.hpp). By default its
    //personal best and the global best.
    LearningSettings learning {};
    //Cognitive acceleration: strength of the pull towards the position the particle learns from, by
    //default its personal best.
    double acceleration1 {1.49445};
    //Social acceleration: strength of the pull towards the global best. Changing it is an error for
    //learning methods without a social influence.
    double acceleration2 {1.49445};
    //Largest velocity in each dimension. Must be positive.
    double max_velocity_rate {0.15};
    //Initial velocities are uniform on [-rate, rate), then clamped to max_velocity_rate. With 0 the
    //swarm starts at rest.
    double initial_velocity_rate {0.02};
    unsigned long long seed {42};  //Seed of all random numbers of the run.
    //If true, ignore the given bounds and search the unit hypercube.
    bool default_bounds {false};

    //Execution.

    PSOBackend backend {PSOBackend::Serial};
    //Number of threads for CpuParallel. Empty: all available. Setting it for Serial is an error.
    std::optional<int> threads {};

    //Console output.

    bool verbose {false};      //Print a summary at the start and end, and progress lines.
    int verbose_interval {1};  //Iterations between two progress lines.
    bool diagnostics {false};  //Measure and print how long each part of the loop takes.
    //Iterations between two diagnostics lines. 0: about 10 lines per run.
    int diagnostics_interval {0};

    //Output files, written to <run_dir>/<optimizer_dir>/.

    std::string run_dir {""};                 //Folder of the run. Empty: current folder.
    std::string optimizer_dir {"optimizer"};  //Subfolder for the optimizer's files.
    //Write the best value found so far, for every iteration, to loss.csv (columns: iteration, f).
    bool save_loss {false};
    //Write the points that the particles moved to, to history.csv (columns: iteration, particle,
    //x0 ... x{d-1}, f), and the bounds to domain.csv (columns: dim, lo, hi). The trials of the
    //learning method Dimensional are not included. history.csv has particles * iterations rows, so
    //it gets large and slow to write for long runs.
    bool save_history {false};
};


/**
 * @brief Result of a PSO run.
 */
struct PSOResult {
    std::vector<double> best_pos;      //Best position found, in physical coordinates.
    double best_val;                   //Objective value at best_pos.
    std::vector<double> loss_history;  //Global best value after each iteration.
    //Inertia weight of each iteration. NaN for iteration 0, which has no velocity update. Empty for
    //methods that give every particle its own weight.
    std::optional<std::vector<double>> inertia_history;
    long long evaluations {0};   //Number of objective evaluations.
    PSODiagnostics diagnostics;  //Timings of the run.
};


/**
 * @brief Optional callback, called at the end of every iteration with the iteration number.
 *
 * An exception thrown by the callback stops the run and is passed on to the caller. The Python
 * binding uses this to react to Ctrl+C.
 */
using PSOIterationHook = std::function<void(int)>;


//---------------------------------------------------------------------------
//INTERNALS of the optimizer, not part of the public interface.
namespace pso_detail {

/**
 * @brief Number of threads for the loop over the particles.
 *
 * @return 1 for the Serial backend and for builds without OpenMP. Otherwise settings.threads, or
 * all available threads if it is empty.
 */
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
 * @brief Index of the calling thread within its parallel loop, 0 outside of one.
 */
inline size_t get_thread_index(){
#ifdef _OPENMP
    return static_cast<size_t>(omp_get_thread_num());
#else
    return 0;
#endif
}

/**
 * @brief Split a block of memory into the intervals of several threads or workers.
 *
 * @param memory count blocks of BestIntervals::memory_size(ndims) doubles.
 */
inline std::vector<BestIntervals> split_intervals(
    double* memory,
    size_t count,
    size_t ndims
){
    std::vector<BestIntervals> intervals;
    for(size_t k = 0; k < count; ++k){
        intervals.emplace_back(memory + k * BestIntervals::memory_size(ndims), ndims);
    }
    return intervals;
}

/**
 * @brief Position in the random stream where a particle's numbers for one block start.
 *
 * Every random number of a run has a fixed position in one stream, which can be read at any
 * position (wyrand.hpp). The numbers are therefore the same whichever thread or process draws them,
 * and in whatever order.
 *
 * The numbers are grouped into blocks: block 0 initializes the swarm, and block i + 1 belongs to
 * iteration i. In every block each particle has 2 * ndims consecutive numbers, two per dimension:
 *      block 0      : initial position, initial velocity
 *      block i + 1  : r1, r2 of the velocity update
 *
 * Positions wrap around at 2^64. Extremely long runs can reach positions that are also used for
 * inertia weights or learning methods (from 2^63 on), so some numbers are used twice. Such runs
 * stay reproducible.
 *
 * @param ndims Number of dimensions.
 * @param block Block number, see above.
 * @param particle_idx Index of the particle.
 */
inline std::uint64_t first_draw(
    size_t ndims,
    std::uint64_t block,
    size_t particle_idx
){
    //calc_cell gives every pair (block, particle) its own number, so no two pairs overlap.
    return 2 * static_cast<std::uint64_t>(ndims) * wyrand::calc_cell(block, particle_idx);
}


//TARGETS OF THE VELOCITY UPDATE. The cognitive and the social influence each pull a particle
//towards a target. The targets are modular: a learning method chooses one for each influence, see
//update_particle. A target type provides get_target(d), its coordinate in dimension d.

/**
 * @brief Target: the particle's personal best.
 */
struct OwnBest {
    const double* best;  //Personal best position of the particle (ndims values).
    double get_target(size_t d) const {
        return best[d];
    }
};

/**
 * @brief Target: the global best.
 */
struct GlobalBest {
    const double* best;  //Global best position (ndims values).
    double get_target(size_t d) const {
        return best[d];
    }
};

/**
 * @brief Target: a combination of several particles' personal bests.
 *
 * Each dimension has an exemplar, the particle whose personal best provides the coordinate in that
 * dimension. Example with 4 dimensions and the exemplars 2, 5, 2, 0:
 *      dimension 0 : particle 2, pbest_pos[2 * 4 + 0]
 *      dimension 1 : particle 5, pbest_pos[5 * 4 + 1]
 *      dimension 2 : particle 2, pbest_pos[2 * 4 + 2]
 *      dimension 3 : particle 0, pbest_pos[0 * 4 + 3]
 */
struct MixedBests {
    const double* pbest_pos;         //Personal best positions of the whole swarm.
    const std::uint32_t* exemplars;  //Exemplar of each dimension (ndims particle indices).
    size_t ndims;                    //Number of dimensions.
    double get_target(size_t d) const {
        return pbest_pos[exemplars[d] * ndims + d];
    }
};

/**
 * @brief No target: the social influence is left out of the velocity update.
 */
struct NoPull {};


//PERTURBATION OF THE COGNITIVE TARGET. Like the targets, it is chosen by the learning method.

/**
 * @brief The cognitive target is used as it is.
 */
struct NoPerturbation {};

/**
 * @brief Perturbation of ECLPSO: in exploited dimensions, move the target randomly around the
 * middle of the interval that all personal bests lie in.
 *
 *      target = target + eta (center - target)
 *
 * eta is normally distributed with mean 1 and the given standard deviation. The target is therefore
 * the middle of the interval on average, and can also end up outside of the interval. An exploited
 * dimension also has its own inertia weight.
 *
 * eta uses the second random number of the dimension, so a method with this perturbation cannot
 * have a social influence.
 */
struct IntervalPerturbation {
    const std::uint32_t* is_exploited;  //1 or 0 for each dimension.
    const double* center;               //Middle of the interval of each dimension.
    double inertia_weight;              //Inertia weight in exploited dimensions.
    double standard_deviation;          //Standard deviation of eta.

    /**
     * @brief The perturbed target.
     *
     * @param uniform Random number on [0, 1).
     */
    double perturb(size_t d, double target, double uniform) const {
        //eta is limited to 10 standard deviations on both sides of its mean.
        const double deviation {std::clamp(get_standard_normal(uniform), -10.0, 10.0)};
        const double eta {1.0 + standard_deviation * deviation};
        return target + eta * (center[d] - target);
    }
};


/**
 * @brief Move one particle: update its velocity and position.
 *
 * In every dimension:
 *      v = w v + acceleration1 r1 (learned - x) + acceleration2 r2 (social - x)
 *      x = x + v
 * with v clamped to the velocity limit. A particle that would leave the unit hypercube is placed on
 * the boundary and its velocity is reversed in that dimension.
 *
 * learned and social are the targets of the cognitive and social influence. Different algorithms
 * plug in different targets, the update itself stays the same. They are template parameters, so the
 * compiler generates a specialized version for each combination, without checks in the loop.
 *
 * Iteration 0 has no velocity update: the particles move with their initial velocities.
 *
 * Only this particle's data is modified, so different particles can be moved at the same time.
 *
 * @param swarm_state The swarm.
 * @param particle_idx Index of the particle to move.
 * @param iteration Current iteration, starting at 0.
 * @param inertia_weight Inertia weight w of this particle in this iteration.
 * @param settings Settings of the run.
 * @param search_lo Lower bounds in physical coordinates.
 * @param search_hi Upper bounds in physical coordinates.
 * @param xphys Output: the new position in physical coordinates (ndims values).
 * @param learned Target of the cognitive influence.
 * @param social Target of the social influence, or NoPull.
 * @param perturbation Perturbation of the cognitive target, or NoPerturbation.
 */
template <typename Learned, typename Social, typename Perturbation>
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
    const Social social,
    const Perturbation perturbation
){

    constexpr bool HAS_SOCIAL {!std::is_same_v<Social, NoPull>};
    constexpr bool HAS_PERTURBATION {!std::is_same_v<Perturbation, NoPerturbation>};
    static_assert(!(HAS_SOCIAL && HAS_PERTURBATION), "Both would use the same random number r2.");

    const size_t ndims {swarm_state.ndims};
    const double vmax {settings.max_velocity_rate};

    //Start of this particle's random numbers for this iteration, see first_draw.
    const std::uint64_t start {wyrand::stream_start(settings.seed)};
    const std::uint64_t first {
        first_draw(ndims, static_cast<std::uint64_t>(iteration) + 1, particle_idx)
    };

    for(size_t d = 0; d < ndims; ++d){
        const size_t index {particle_idx * ndims + d};
        //References: writing to pos and vel changes the swarm.
        double& pos {swarm_state.pos[index]};
        double& vel {swarm_state.vel[index]};

        //Velocity update. Iteration 0 uses the initial velocities, which are already clamped.
        if(iteration != 0){
            //Two random numbers per dimension: r1 at an even position, r2 right after it.
            const double r1 {wyrand::draw_unit(start, first + 2 * d)};
            double target {learned.get_target(d)};
            double weight {inertia_weight};
            if constexpr(HAS_PERTURBATION){
                if(perturbation.is_exploited[d]){
                    const double r2 {wyrand::draw_unit(start, first + 2 * d + 1)};
                    target = perturbation.perturb(d, target, r2);
                    weight = perturbation.inertia_weight;
                }
            }
            const double cognitive_influence {target - pos};

            //The order of the additions affects rounding. pso_workers.hpp and the Python reference
            //in the tests rely on identical results, so keep it.
            vel = (weight * vel)                                        //Inertia term.
                + (settings.acceleration1 * r1 * cognitive_influence);  //Cognitive influence.
            //Decided at compile time. Without a social influence, r2 is not even drawn.
            if constexpr(HAS_SOCIAL){
                const double r2 {wyrand::draw_unit(start, first + 2 * d + 1)};
                const double social_influence {social.get_target(d) - pos};
                //Social influence.
                vel = vel + (settings.acceleration2 * r2 * social_influence);
            }
            vel = std::clamp(vel, -vmax, vmax);
        }

        //Position update.
        pos = pos + vel;

        //Boundary handling: place the particle on the boundary and reverse its velocity.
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
 * @brief Move one particle, with the targets of the run's learning method.
 *
 * Selects the targets and calls move_particle. A new learning method needs its own case here.
 *
 * @param learning_state State of the learning method. Methods with exemplars may choose new ones
 * for this particle before it moves.
 *
 * The other parameters are those of move_particle.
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

    //Index of the particle's first value in arrays with ndims values per particle.
    const size_t row {particle_idx * swarm_state.ndims};
    //Calls move_particle with the given targets, all other arguments stay the same.
    auto move = [&](auto learned, auto social, auto perturbation){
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
            social,
            perturbation
        );
    };
    //The mix of personal bests that the particle follows, for methods with exemplars.
    auto choose_mixed_bests = [&]{
        learning_state.refresh_exemplars(
            particle_idx,
            iteration,
            swarm_state.pbest_val,
            wyrand::stream_start(settings.seed)
        );
        return MixedBests{
            swarm_state.pbest_pos.data(),
            &learning_state.exemplars[row],
            swarm_state.ndims
        };
    };

    switch(learning_state.parameters.method){
        case LearningMethod::Standard:
            move(
                OwnBest{&swarm_state.pbest_pos[row]},
                GlobalBest{swarm_state.gbest_pos.data()},
                NoPerturbation{}
            );
            break;
        case LearningMethod::Comprehensive:
            move(choose_mixed_bests(), NoPull{}, NoPerturbation{});
            break;
        case LearningMethod::EnhancedComprehensive:
            if(learning_state.parameters.perturbation != 0.0){
                move(
                    choose_mixed_bests(),
                    NoPull{},
                    IntervalPerturbation{
                        learning_state.is_exploited.data(),
                        learning_state.interval_center.data(),
                        learning_state.parameters.perturbation_inertia,
                        learning_state.parameters.perturbation_std
                    }
                );
            }
            else{
                move(choose_mixed_bests(), NoPull{}, NoPerturbation{});
            }
            break;
        case LearningMethod::Dimensional:
            //learn_dimensions has already updated the exemplar.
            move(
                OwnBest{&learning_state.exemplar_pos[row]},
                GlobalBest{swarm_state.gbest_pos.data()},
                NoPerturbation{}
            );
            break;
    }
}

/**
 * @brief Update the personal best of one particle if its current position is better.
 *
 * @param f_val Objective value at the particle's current position. NaN never counts as better.
 * @return Whether the personal best improved.
 */
inline bool update_personal_best(
    GBSwarmTopology& swarm_state,
    size_t particle_idx,
    double f_val
){
    //Written as !(a < b) instead of a >= b, so that NaN is rejected too.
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
 * @brief Include the personal best of one particle in the intervals of its thread or worker.
 *
 * Called right after the evaluation, when the position is still in the cache. The personal best
 * itself is only updated at the end of the iteration, so this uses the position that it will have
 * then.
 *
 * @param f_val Objective value at the particle's current position.
 */
inline void include_personal_best(
    BestIntervals& intervals,
    GBSwarmTopology& swarm_state,
    size_t particle_idx,
    double f_val
){
    const double pbest_val {swarm_state.pbest_val[particle_idx]};
    if(f_val < pbest_val){
        intervals.include(swarm_state.x(particle_idx));
    }
    else if(pbest_val < std::numeric_limits<double>::infinity()){
        intervals.include(&swarm_state.pbest_pos[particle_idx * swarm_state.ndims]);
    }
    else{
        intervals.include_unknown();
    }
}

/**
 * @brief Process the objective value of one particle after its evaluation.
 *
 * Passes the value to the inertia method if it needs it, then updates the personal best. For
 * learning methods in which particles read each other's personal bests, the personal best is left
 * unchanged, because other threads may still be reading it. update_personal_bests then updates it
 * at the end of the iteration.
 *
 * Different particles can be processed at the same time if every thread has its own counter and
 * intervals.
 *
 * @param f_val Objective value at the particle's current position.
 * @param successes Counter of particles that improved their personal best. Only updated if the
 * inertia method uses it.
 * @param intervals Intervals of the personal bests. Only updated if the learning method uses them.
 */
inline void record_evaluation(
    GBSwarmTopology& swarm_state,
    InertiaState& inertia_state,
    LearningState& learning_state,
    size_t particle_idx,
    double f_val,
    size_t& successes,
    BestIntervals& intervals
){
    if(inertia_state.uses_values){
        inertia_state.record_value(
            particle_idx,
            f_val,
            swarm_state.pbest_val[particle_idx],
            successes
        );
    }
    if(learning_state.uses_intervals){
        include_personal_best(intervals, swarm_state, particle_idx, f_val);
    }
    if(!learning_state.reads_other_bests){
        const bool improved {update_personal_best(swarm_state, particle_idx, f_val)};
        learning_state.record_result(particle_idx, improved);
    }
}

/**
 * @brief Update the personal bests of all particles at the end of an iteration.
 *
 * For learning methods in which particles read each other's personal bests
 * (LearningState::reads_other_bests). Must be called from one thread, after all particles have been
 * moved and evaluated.
 *
 * @param fvals Objective value of every particle in this iteration.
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
    if(!learning_state.ranking.empty()){
        learning_state.sort_personal_bests(swarm_state.pbest_val);
    }
}

/**
 * @brief Merge the intervals of all threads or workers, pass them to the learning method, and reset
 * them for the next iteration. Must be called from one thread.
 *
 * @param intervals Intervals of every thread or worker. Together they include all particles.
 * @param search_lo Lower bounds in physical coordinates (ndims values).
 * @param search_hi Upper bounds in physical coordinates (ndims values).
 */
inline void finish_intervals(
    LearningState& learning_state,
    std::span<BestIntervals> intervals,
    const double* search_lo,
    const double* search_hi
){
    for(size_t k = 1; k < intervals.size(); ++k){
        intervals[0].merge(intervals[k]);
    }
    learning_state.update_exploitation(intervals[0], search_lo, search_hi);
    for(BestIntervals& part : intervals){
        part.reset();
    }
}

/**
 * @brief Update the global best from the personal bests.
 *
 * Must be called from one thread, after all personal bests of the iteration are up to date. If
 * several particles share the best value, the one with the lowest index is used.
 */
inline void update_global_best(GBSwarmTopology& swarm_state){
    const size_t ndims {swarm_state.ndims};

    for(size_t particle_idx = 0; particle_idx < swarm_state.nparticles; ++particle_idx){
        //Strictly smaller, so on a tie the first particle is kept.
        if(swarm_state.pbest_val[particle_idx] < swarm_state.gbest_val){
            swarm_state.gbest_val = swarm_state.pbest_val[particle_idx];
            const double* best {&swarm_state.pbest_pos[particle_idx * ndims]};
            std::copy(best, best + ndims, swarm_state.gbest_pos.begin());
        }
    }
}

/**
 * @brief Update the best trial of the run at the end of an iteration, for learning methods with
 * trials. With share_trials it replaces the global best if it is better.
 *
 * Must be called from one thread, after the global best has been updated.
 */
inline void finish_trials(GBSwarmTopology& swarm_state, LearningState& learning_state){
    learning_state.update_best_trial();

    const double trial_val {learning_state.best_trial_val[0]};
    if(learning_state.parameters.share_trials != 0.0 && trial_val < swarm_state.gbest_val){
        swarm_state.gbest_val = trial_val;
        std::copy(
            learning_state.best_trial_pos.begin(),
            learning_state.best_trial_pos.end(),
            swarm_state.gbest_pos.begin()
        );
    }
}

/**
 * @brief The best point of the run so far, for the result and the console.
 */
struct ReportedBest {
    double value;
    const double* position;  //In unit hypercube coordinates (ndims values).
};

/**
 * @brief The global best, or the best trial position of the learning method if it is better.
 *
 * Without share_trials, trials do not change the global best, so they are considered here. Must be
 * called from one thread, after finish_trials.
 */
inline ReportedBest get_reported_best(
    const GBSwarmTopology& swarm_state,
    const LearningState& learning_state
){
    if(learning_state.uses_trials && learning_state.best_trial_val[0] < swarm_state.gbest_val){
        return {learning_state.best_trial_val[0], learning_state.best_trial_pos.data()};
    }
    return {swarm_state.gbest_val, swarm_state.gbest_pos.data()};
}

/**
 * @brief The swarm data that the learn step reads.
 */
inline LearnInput get_learn_input(
    const GBSwarmTopology& swarm_state,
    const std::vector<double>& search_lo,
    const std::vector<double>& search_hi
){
    return {
        swarm_state.pbest_pos,
        swarm_state.pbest_val,
        swarm_state.gbest_pos,
        search_lo.data(),
        search_hi.data()
    };
}

/**
 * @brief Check the settings and bounds of a run, and determine the bounds to search in.
 *
 * The parameters of the inertia and learning methods are checked separately, by resolve_inertia and
 * resolve_learning.
 *
 * @param lo Lower bounds given by the user (ndims values, ignored with default_bounds).
 * @param hi Upper bounds given by the user (ndims values, ignored with default_bounds).
 * @param search_lo Output: lower bounds of the search.
 * @param search_hi Output: upper bounds of the search.
 * @throws std::invalid_argument if a setting or bound is invalid.
 */
inline void validate_and_build_bounds(
    size_t ndims,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    const PSOSettings& settings,
    std::vector<double>& search_lo,
    std::vector<double>& search_hi
){

    //General settings.
    if(settings.particles == 0 || ndims == 0){
        throw std::invalid_argument("Number of particles and dimensions must not be 0!");
    }
    if(settings.iterations < 0){
        throw std::invalid_argument("Iterations must not be negative!");
    }
    //!(a > 0) instead of a <= 0 also catches NaN.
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

    //Requirements of the learning method.
    const LearningMethodInfo& learning {get_learning_info(settings.learning.method)};
    if(settings.particles < learning.min_particles){
        throw std::invalid_argument(
            "Learning method '" + learning.name + "' needs at least "
            + std::to_string(learning.min_particles) + " particles!"
        );
    }
    //PSOSettings{} holds the defaults: any other value was set by the user, but would do nothing.
    if(!learning.has_social_pull && settings.acceleration2 != PSOSettings{}.acceleration2){
        throw std::invalid_argument(
            "Learning method '" + learning.name
            + "' has no social pull, so it does not use acceleration2! Its factor is acceleration1."
        );
    }

    //Bounds: the unit hypercube, unless the user's bounds are used.
    search_lo.assign(ndims, 0.0);
    search_hi.assign(ndims, 1.0);
    if(!settings.default_bounds){
        if(lo.size() != ndims || hi.size() != ndims){
            throw std::invalid_argument("Lower bound and upper bound arrays must have d entries");
        }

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
 * @brief The optimization loop behind run_pso and run_pso_batch.
 *
 * Every iteration has two parts:
 *  1. Move and evaluate all particles. Learning methods with trials (LearningState::uses_trials) do
 *     their learn step before.
 *  2. On one thread: update the bests and the inertia weights, then write the output.
 *
 * @tparam Batch Which kind of objective is used:
 *      false : evaluates one point, see run_pso. Called from the threads that move the particles.
 *      true  : evaluates the whole swarm, see run_pso_batch. Called from the calling thread.
 *
 * The parameters are those of run_pso.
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
    //Default: about 10 diagnostics lines per run.
    const int diagnostics_interval {
        settings.diagnostics_interval > 0 ? settings.diagnostics_interval
                                          : std::max(1, iterations / 10)
    };

    //Timings of the whole run, and of the iterations since the last diagnostics line.
    PSODiagnostics stats(threads, Batch, print_diagnostics);
    PSODiagnostics window(threads, Batch, print_diagnostics);
    int window_start {0};

    //State of the run: the swarm, the inertia weights and the learning method.
    GBSwarmTopology swarm_state(
        nparticles,
        ndims,
        settings.seed,
        settings.initial_velocity_rate,
        settings.max_velocity_rate
    );
    InertiaState inertia_state(resolve_inertia(settings.inertia), nparticles, iterations, nullptr);
    inertia_state.initialize(settings.seed);
    LearningState learning_state(resolve_learning(settings.learning), nparticles, ndims, nullptr);
    learning_state.initialize();
    if(is_reduced_to_comprehensive(settings.learning)){
        std::cerr << "Warning: Both ECLPSO parts are turned off, running CLPSO instead."
                  << std::endl;
    }

    //Intervals of the personal bests, one object per thread. Without memory if they are not used.
    std::vector<BestIntervals> intervals(static_cast<size_t>(threads));
    std::vector<double> intervals_memory;
    if(learning_state.uses_intervals){
        intervals_memory.resize(intervals.size() * BestIntervals::memory_size(ndims));
        intervals = split_intervals(intervals_memory.data(), intervals.size(), ndims);
        for(BestIntervals& part : intervals){
            part.reset();
        }
    }

    //Positions in physical coordinates (row-major, nparticles x ndims) and their objective values.
    std::vector<double> xphys(nparticles * ndims);
    std::vector<double> fvals(nparticles);

    //Learners of every thread, only used by methods with trials.
    std::vector<LearnerList> learner_lists(static_cast<size_t>(threads));

    PSOResult result;
    result.loss_history.reserve(static_cast<size_t>(iterations));

    //Output files.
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

    //Main loop.
    for(int iteration = 0; iteration < iterations; ++iteration){
        const auto iter_start {Clock::now()};
        IterationTimes times;
        //Particles that improved their personal best, if the inertia method uses this number.
        size_t successes {0};
        //Evaluations of the learn step.
        size_t trials {0};
        double trials_s {0.0}, trials_objective_s {0.0};

        //Learn step, once there are personal bests.
        if(learning_state.uses_trials && iteration > 0){
            const LearnInput learn_input {get_learn_input(swarm_state, search_lo, search_hi)};
            if constexpr(!Batch){
                //Every particle is a group of its own. Only some particles learn, and one that does
                //takes much longer, so free threads take the next particle (dynamic scheduling).
                #pragma omp parallel for schedule(dynamic) num_threads(threads) if(threads > 1) \
                    reduction(+:trials, trials_objective_s)
                for(size_t particle_idx = 0; particle_idx < nparticles; ++particle_idx){
                    double value {0.0};  //Value of the current trial.
                    auto evaluate = [&](
                        const double* X,
                        size_t /*n: always 1*/,
                        size_t dim,
                        double* values
                    ){
                        if(!print_diagnostics){
                            values[0] = objective(X, dim);
                            return true;
                        }
                        const auto t0 {Clock::now()};
                        values[0] = objective(X, dim);
                        trials_objective_s += seconds_between(t0, Clock::now());
                        return true;
                    };
                    trials += learn_dimensions(
                        learning_state,
                        learn_input,
                        particle_idx,
                        1,
                        evaluate,
                        &xphys[particle_idx * ndims],
                        &value,
                        learner_lists[get_thread_index()]
                    );
                }
            }
            else{
                //The whole swarm is one group.
                auto evaluate = [&](
                    const double* X,
                    size_t n,
                    size_t dim,
                    double* values
                ){
                    const auto t0 {Clock::now()};
                    const double inner {objective(X, n, dim, values)};
                    const double call_s {seconds_between(t0, Clock::now())};
                    trials_s += call_s;
                    trials_objective_s += inner >= 0.0 ? inner : call_s;
                    return true;
                };
                trials = learn_dimensions(
                    learning_state,
                    learn_input,
                    0,
                    nparticles,
                    evaluate,
                    xphys.data(),
                    fvals.data(),
                    learner_lists[0]
                );
            }
        }

        if constexpr(!Batch){
            //Move and evaluate the particles. With static scheduling each thread gets one block of
            //consecutive particles, so threads rarely write to the same cache line. The branch with
            //diagnostics does the same work and also measures the time of each step.
            //
            //reduction gives each thread its own copy of the counters and adds them up at the end.
            //if(threads > 1) avoids the cost of starting OpenMP for serial runs.
            double update_acc {0.0}, objective_acc {0.0};
            #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1) \
                reduction(+:update_acc, objective_acc, successes)
            for(size_t particle_idx = 0; particle_idx < nparticles; ++particle_idx){
                double* x {&xphys[particle_idx * ndims]};
                const double inertia_weight {
                    inertia_state.get_inertia_weight(particle_idx, iteration)
                };
                if(print_diagnostics){
                    //t0 to t1: move, t1 to t2: objective, after t2: personal best.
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
                        successes,
                        intervals[get_thread_index()]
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
                        successes,
                        intervals[get_thread_index()]
                    );
                }
            }
            times.swarm_s = seconds_between(iter_start, Clock::now());
            times.update_s = update_acc;
            times.objective_s = objective_acc + trials_objective_s;
        }
        else{
            //Move all particles, then evaluate them in one call.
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
            times.swarm_s = seconds_between(iter_start, t_moved) - trials_s;
            times.update_s = times.swarm_s;

            const double inner {
                objective(static_cast<const double*>(xphys.data()), nparticles, ndims, fvals.data())
            };
            const auto t_evaluated {Clock::now()};
            const double call_s {seconds_between(t_moved, t_evaluated)};
            times.evaluate_s = call_s + trials_s;
            //Without a measurement from the objective, use the duration of the whole call.
            times.objective_s = (inner >= 0.0 ? inner : call_s) + trials_objective_s;

            //Serial: comparing and copying is cheap next to a batch objective.
            for(size_t particle_idx = 0; particle_idx < nparticles; ++particle_idx){
                record_evaluation(
                    swarm_state,
                    inertia_state,
                    learning_state,
                    particle_idx,
                    fvals[particle_idx],
                    successes,
                    intervals[0]
                );
            }
        }

        //Update the bests, then the inertia weights of the next iteration. Unless
        //reads_other_bests is set, record_evaluation has already updated the personal bests.
        const auto t_best {Clock::now()};
        if(learning_state.reads_other_bests){
            update_personal_bests(swarm_state, learning_state, fvals);
        }
        if(learning_state.uses_intervals){
            finish_intervals(learning_state, intervals, search_lo.data(), search_hi.data());
        }
        update_global_best(swarm_state);
        if(learning_state.uses_trials){
            finish_trials(swarm_state, learning_state);
        }
        inertia_state.finish_iteration(
            iteration,
            swarm_state.pbest_val,
            swarm_state.gbest_val,
            successes
        );
        const double best_val {get_reported_best(swarm_state, learning_state).value};
        result.loss_history.push_back(best_val);
        const auto t_output {Clock::now()};
        times.best_s = seconds_between(t_best, t_output);
        if constexpr(Batch){
            //Include the loop over record_evaluation above.
            times.best_s += seconds_between(iter_start, t_best) - times.swarm_s - times.evaluate_s;
        }

        //Output of this iteration.
        if(track_history){
            append_history(history_file, iteration, xphys, fvals, ndims);
        }
        const double elapsed_ms {1000.0 * seconds_between(iter_start, Clock::now())};
        //Every verbose_interval iterations, and always after the last one.
        if(settings.verbose && iteration > 0
           && (iteration % settings.verbose_interval == 0 || iteration == iterations - 1)){
            print_iteration_line(iteration, best_val, elapsed_ms);
        }

        //Add up the timings.
        times.output_s = seconds_between(t_output, Clock::now());
        add_iteration(stats, times, nparticles + trials);
        add_iteration(window, times, nparticles + trials);

        //Diagnostics line.
        if(print_diagnostics
           && ((iteration + 1) % diagnostics_interval == 0 || iteration == iterations - 1)){
            const auto t_diag {Clock::now()};
            print_diagnostics_window(window, window_start, iteration, best_val);
            //Start a new window. Printing counts as output time.
            window.reset_times();
            window_start = iteration + 1;
            stats.output_s += seconds_between(t_diag, Clock::now());
        }

        if(on_iteration){
            on_iteration(iteration);
        }
    }

    //Finish the output files.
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

    //Collect the result, with the best position in physical coordinates.
    const ReportedBest best {get_reported_best(swarm_state, learning_state)};
    result.best_val = best.value;
    result.best_pos.resize(ndims);
    for(size_t d = 0; d < ndims; ++d){
        result.best_pos[d] = search_lo[d] + best.position[d] * (search_hi[d] - search_lo[d]);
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
 * @brief Minimize a C++ objective that evaluates one point at a time.
 *
 * With the CpuParallel backend the objective is called from several threads at once, so it must be
 * thread safe.
 *
 * Example:
 *      problems::Rastrigin problem;
 *      std::vector<double> lo(10, problem.lo), hi(10, problem.hi);
 *      PSOResult result = run_pso(problem, 10, lo, hi);
 *
 * @tparam ObjectiveFunction Any callable with the signature double f(const double* x, size_t d).
 * @param f Objective to minimize. x is a position in physical coordinates (d values).
 * @param ndims Number of dimensions.
 * @param lo Lower bound of every dimension, in physical coordinates.
 * @param hi Upper bound of every dimension, in physical coordinates.
 * @param settings Settings of the run.
 * @param on_iteration Optional callback, see PSOIterationHook.
 * @return Best position and value found, with the history and timings of the run.
 * @throws std::invalid_argument if a setting or bound is invalid.
 * @throws std::runtime_error if an output file cannot be opened.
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
 * @brief Minimize an objective that evaluates the whole swarm in one call.
 *
 * The objective is called once per iteration, always from the calling thread. Suited to objectives
 * that are not thread safe, or that are faster on many points at once (e.g. vectorized numpy code).
 * The backend setting only affects how the particles are moved.
 *
 * @tparam BatchObjective Any callable with the signature
 * double f(const double* X, size_t n, size_t d, double* out).
 * @param f Objective to minimize. X holds n positions in physical coordinates (row-major, n x d),
 *          and the n objective values must be written to out. The return value is the time in
 *          seconds spent on the evaluation itself, for the diagnostics, or a negative number if
 *          unknown.
 *
 * The other parameters, the result and the exceptions are those of run_pso.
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
 * @brief Call signature of version 0.1, kept for existing code. New code should use run_pso.
 *
 * Uses the CpuParallel backend on all available threads. See PSOSettings for the parameters that
 * are not listed here.
 *
 * @param it Number of iterations.
 * @param n Number of particles.
 * @param d Number of dimensions.
 * @param optimizer_name Folder of the run (PSOSettings::run_dir). If not empty, history.csv and
 *                       domain.csv are written as well.
 * @param loss_history Whether to write loss.csv.
 * @return See run_pso.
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
    settings.backend = PSOBackend::CpuParallel;
    return run_pso(f, d, lo, hi, settings);
}
