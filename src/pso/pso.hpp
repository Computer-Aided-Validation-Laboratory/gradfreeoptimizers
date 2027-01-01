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
 *  - multi_swarm/multi_swarm.hpp : several swarms that solve one problem together.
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
#include <deque>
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
#include "multi_swarm/multi_swarm.hpp"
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
    size_t ndims;       //Number of dimensions that the swarm optimizes.
    wyrand::ParticleNumbering numbering;  //Which random numbers the particles use.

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
     * @brief Create a swarm without initializing its values.
     *
     * @param shared_memory Existing block of memory_size(nparticles_, ndims_) doubles. It must
     *                      outlive this object. If nullptr, the swarm allocates its own block.
     */
    GBSwarmTopology(
        size_t nparticles_,
        size_t ndims_,
        const wyrand::ParticleNumbering& numbering_,
        double* shared_memory
    )
        : nparticles(nparticles_),
          ndims(ndims_),
          numbering(numbering_),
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
    size_t particles {20};  //Number of particles. With several swarms, of each swarm.

    //Algorithm.

    //Inertia weight: a number, or a method that varies it during the run (inertia/inertia.hpp).
    InertiaSettings inertia {};
    //Which best positions a particle is pulled towards (learning/learning.hpp). By default its
    //personal best and the global best.
    LearningSettings learning {};
    //One swarm, or several that solve the problem together (multi_swarm/multi_swarm.hpp).
    MultiSwarmSettings multi_swarm {};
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

    //Execution.

    //Number of threads that move the particles, at least 1. Does not affect the results. One thread
    //is the fastest for cheap objectives. More are worthwhile once evaluating the whole swarm takes
    //clearly longer than starting the threads (tens of microseconds per iteration).
    int threads {1};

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
    //methods that give every particle or every swarm its own weight.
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
 * @return settings.threads, or 1 for builds without OpenMP.
 */
inline int resolve_threads(const PSOSettings& settings){
#ifdef _OPENMP
    return settings.threads;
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
 * iteration i. In every block each particle has 2 * total_ndims consecutive numbers, two per
 * dimension:
 *      block 0      : initial position, initial velocity
 *      block i + 1  : r1, r2 of the velocity update
 * A swarm that only optimizes some of the dimensions uses the first 2 * ndims of them.
 *
 * Positions wrap around at 2^64. Extremely long runs can reach positions that are also used for
 * inertia weights or learning methods (from 2^63 on), so some numbers are used twice. Such runs
 * stay reproducible.
 *
 * @param numbering Which numbers belong to the swarm of the particle.
 * @param block Block number, see above.
 * @param particle_idx Index of the particle.
 */
inline std::uint64_t first_draw(
    const wyrand::ParticleNumbering& numbering,
    std::uint64_t block,
    size_t particle_idx
){
    //Every pair (block, particle) has its own cell, so no two pairs overlap.
    return 2 * numbering.total_ndims * numbering.get_cell(block, particle_idx);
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
        first_draw(
            swarm_state.numbering,
            static_cast<std::uint64_t>(iteration) + 1,
            particle_idx
        )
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
 * @return Whether the value is better than the personal best. False for NaN.
 */
inline bool record_evaluation(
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
    if(learning_state.reads_other_bests){
        return f_val < swarm_state.pbest_val[particle_idx];
    }
    const bool improved {update_personal_best(swarm_state, particle_idx, f_val)};
    learning_state.record_result(particle_idx, improved);
    return improved;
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

//SWARMS OF A RUN. Usually there is only one. With a multi-swarm method there are several, which
//take turns or move at the same time (multi_swarm/multi_swarm.hpp).

/**
 * @brief Everything that determines the swarms of a run, with all defaults filled in. Contains only
 * plain values, so that it can be stored in memory shared between processes.
 */
struct SwarmSetup {
    size_t nparticles;  //Number of particles of every swarm.
    size_t ndims;       //Number of dimensions of the problem.
    int iterations;
    InertiaParameters inertia;
    LearningParameters learning;
    MultiSwarmParameters multi_swarm;
};

/**
 * @throws std::invalid_argument if a parameter of a method is invalid.
 */
inline SwarmSetup resolve_setup(const PSOSettings& settings, size_t ndims){
    return {
        settings.particles,
        ndims,
        settings.iterations,
        resolve_inertia(settings.inertia),
        resolve_learning(settings.learning),
        resolve_multi_swarm(settings.multi_swarm, ndims)
    };
}

/**
 * @brief One swarm of a run, with its own inertia weights and learning data.
 *
 * The values are stored in one block of memory_size doubles provided by the caller, or in memory
 * owned by the members.
 */
struct SubSwarm {
    SwarmPart part;
    std::vector<double> lo;  //Lower bounds of its dimensions, in physical coordinates.
    std::vector<double> hi;  //Upper bounds of its dimensions, in physical coordinates.
    GBSwarmTopology swarm_state;
    InertiaState inertia_state;
    LearningState learning_state;
    std::vector<double> owned_intervals;  //Memory of the intervals, if owned by this object.
    //Intervals of the personal bests, one object per thread or worker. Without memory if the
    //learning method does not use them.
    std::vector<BestIntervals> intervals;

    /**
     * @brief Set up the swarm without initializing its values, see initialize_swarms.
     *
     * @param search_lo Lower bounds of all dimensions of the problem.
     * @param search_hi Upper bounds of all dimensions of the problem.
     * @param nintervals Number of threads or workers that need their own intervals.
     * @param shared_memory Existing block of memory_size doubles. It must outlive this object. If
     *                      nullptr, the swarm allocates its own memory.
     */
    SubSwarm(
        const SwarmSetup& setup,
        const SwarmPart& part_,
        const std::vector<double>& search_lo,
        const std::vector<double>& search_hi,
        size_t nintervals,
        double* shared_memory
    )
        : part(part_),
          lo(&search_lo[part_.first_dim], &search_lo[part_.first_dim] + part_.ndims),
          hi(&search_hi[part_.first_dim], &search_hi[part_.first_dim] + part_.ndims),
          swarm_state(
              setup.nparticles,
              part_.ndims,
              {setup.ndims, part_.first_particle},
              shared_memory
          ),
          inertia_state(
              setup.inertia,
              setup.nparticles,
              setup.iterations,
              shared_memory ? shared_memory + inertia_offset(setup, part_) : nullptr
          ),
          learning_state(
              setup.learning,
              setup.nparticles,
              part_.ndims,
              {setup.ndims, part_.first_particle},
              shared_memory ? shared_memory + learning_offset(setup, part_) : nullptr
          ),
          intervals(nintervals){

        if(learning_state.uses_intervals){
            double* memory {shared_memory + intervals_offset(setup, part)};
            if(!shared_memory){
                owned_intervals.resize(nintervals * BestIntervals::memory_size(part.ndims));
                memory = owned_intervals.data();
            }
            intervals = split_intervals(memory, nintervals, part.ndims);
        }
    }

    //Position of each part in the block. The swarm comes first.
    static size_t inertia_offset(const SwarmSetup& setup, const SwarmPart& part){
        return GBSwarmTopology::memory_size(setup.nparticles, part.ndims);
    }
    static size_t learning_offset(const SwarmSetup& setup, const SwarmPart& part){
        return inertia_offset(setup, part)
            + InertiaState::memory_size(setup.inertia, setup.nparticles, setup.iterations);
    }
    static size_t intervals_offset(const SwarmSetup& setup, const SwarmPart& part){
        return learning_offset(setup, part)
            + LearningState::memory_size(setup.learning, setup.nparticles, part.ndims);
    }

    /**
     * @brief Number of doubles needed in shared memory.
     */
    static size_t memory_size(const SwarmSetup& setup, const SwarmPart& part, size_t nintervals){
        const bool uses_intervals {get_learning_info(setup.learning.method).uses_intervals};
        return intervals_offset(setup, part)
            + (uses_intervals ? nintervals * BestIntervals::memory_size(part.ndims) : 0);
    }
};

/**
 * @brief Number of doubles needed in shared memory by all swarms of a run.
 */
inline size_t count_swarm_doubles(const SwarmSetup& setup, size_t nintervals){
    size_t doubles {0};
    for(const SwarmPart& part :
        split_dimensions(setup.multi_swarm, setup.ndims, setup.nparticles)){
        doubles += SubSwarm::memory_size(setup, part, nintervals);
    }
    return doubles;
}

/**
 * @brief Set up all swarms of a run, in the order in which they take turns.
 *
 * @param shared_memory Existing block of count_swarm_doubles doubles, or nullptr. See SubSwarm for
 *                      the other parameters.
 * @return A deque, because swarms cannot be moved in memory, which a vector would need.
 */
inline std::deque<SubSwarm> build_swarms(
    const SwarmSetup& setup,
    const std::vector<double>& search_lo,
    const std::vector<double>& search_hi,
    size_t nintervals,
    double* shared_memory
){
    std::deque<SubSwarm> swarms;
    for(const SwarmPart& part :
        split_dimensions(setup.multi_swarm, setup.ndims, setup.nparticles)){
        swarms.emplace_back(setup, part, search_lo, search_hi, nintervals, shared_memory);
        if(shared_memory){
            shared_memory += SubSwarm::memory_size(setup, part, nintervals);
        }
    }
    return swarms;
}

/**
 * @brief Draw the initial swarms, and reset all bests, weights and learning data.
 *
 * The first context consists of the initial position of the first particle of every part swarm.
 */
inline void initialize_swarms(
    std::deque<SubSwarm>& swarms,
    SwarmContext& context,
    const PSOSettings& settings
){
    for(SubSwarm& swarm : swarms){
        swarm.swarm_state.initialize(
            settings.seed,
            settings.initial_velocity_rate,
            settings.max_velocity_rate
        );
        swarm.inertia_state.initialize(settings.seed);
        swarm.learning_state.initialize();
        for(BestIntervals& part : swarm.intervals){
            part.reset();
        }
        if(swarm.part.needs_context){
            //The global best of a part swarm is always its part of the context.
            const double* first_position {swarm.swarm_state.x(0)};
            std::copy(
                first_position,
                first_position + swarm.part.ndims,
                swarm.swarm_state.gbest_pos.begin()
            );
            context.replace_part(swarm.part, first_position, swarm.lo, swarm.hi);
        }
    }
    if(!context.value.empty()){
        context.value[0] = std::numeric_limits<double>::infinity();
        std::fill(
            context.overwritten_particle.begin(),
            context.overwritten_particle.end(),
            NO_PARTICLE
        );
    }
}


//TURNS. In every iteration, all swarms take one turn.

/**
 * @brief The swarms that move at the same time: one, or all swarms with parallel_swarms.
 *
 * Their particles are numbered from 0 to nswarms * nparticles - 1, one swarm after the other.
 */
struct Turn {
    size_t first_swarm;  //Index of its first swarm.
    size_t nswarms;
    SubSwarm* first;     //Its first swarm. If it is the only one, no particle has to look it up.
};

/**
 * @param first_swarm Index of the first swarm of the turn.
 */
inline Turn make_turn(std::deque<SubSwarm>& swarms, size_t first_swarm, size_t nswarms){
    return {first_swarm, nswarms, &swarms[first_swarm]};
}

/**
 * @brief A particle of a turn: its swarm, the index of this swarm, and its own index in the swarm.
 */
struct TurnParticle {
    SubSwarm* swarm;
    size_t swarm_idx;
    size_t particle_idx;
};

/**
 * @brief Find a particle of a turn by its number.
 */
inline TurnParticle find_particle(
    std::deque<SubSwarm>& swarms,
    const Turn& turn,
    size_t nparticles,
    size_t number
){
    if(turn.nswarms == 1){
        return {turn.first, turn.first_swarm, number};
    }
    const size_t swarm_idx {turn.first_swarm + number / nparticles};
    return {&swarms[swarm_idx], swarm_idx, number % nparticles};
}


//EXCHANGE between the part swarms and the full swarm, see multi_swarm/multi_swarm.hpp.

/**
 * @brief The best point of the other side: the context for the full swarm, and the part of the full
 * swarm's global best for a part swarm. The value is +infinity if there is nothing to exchange.
 */
inline ReportedBest get_exchanged_best(
    const std::deque<SubSwarm>& swarms,
    const SwarmContext& context,
    const SwarmPart& part
){
    const SubSwarm& last {swarms.back()};
    const bool has_exchange {!context.value.empty() && !last.part.needs_context};
    if(!has_exchange){
        return {std::numeric_limits<double>::infinity(), nullptr};
    }
    if(part.needs_context){
        return {last.swarm_state.gbest_val, &last.swarm_state.gbest_pos[part.first_dim]};
    }
    return {context.value[0], context.position.data()};
}

/**
 * @brief Choose the particle of a swarm that is overwritten: a random one of the first half, but
 * none whose personal best is the global best.
 *
 * @param uniform Random number on [0, 1).
 * @return Index of the particle, or NO_PARTICLE if none is left.
 */
inline size_t choose_overwritten_particle(const GBSwarmTopology& swarm_state, double uniform){
    const size_t ndims {swarm_state.ndims};
    auto is_best = [&](size_t particle_idx){
        const double* pbest {&swarm_state.pbest_pos[particle_idx * ndims]};
        return std::equal(pbest, pbest + ndims, swarm_state.gbest_pos.begin());
    };

    const size_t half {swarm_state.nparticles / 2};
    size_t candidates {0};
    for(size_t particle_idx = 0; particle_idx < half; ++particle_idx){
        candidates += is_best(particle_idx) ? 0 : 1;
    }

    //Every candidate has the same probability.
    size_t place {static_cast<size_t>(uniform * static_cast<double>(candidates))};
    for(size_t particle_idx = 0; particle_idx < half; ++particle_idx){
        if(is_best(particle_idx)){
            continue;
        }
        if(place == 0){
            return particle_idx;
        }
        --place;
    }
    return NO_PARTICLE;
}

/**
 * @brief Prepare a turn. Called from one thread, before the particles move.
 *
 * Another swarm may have improved the context since the last turn of a swarm. The global best of a
 * part swarm is its part of the context, so it has the same value. The values of the personal bests
 * are not updated: they belong to the context of their evaluation.
 */
inline void start_turn(
    std::deque<SubSwarm>& swarms,
    const Turn& turn,
    SwarmContext& context,
    int iteration,
    unsigned long long seed
){
    if(context.value.empty()){
        return;
    }
    for(size_t k = 0; k < turn.nswarms; ++k){
        const size_t swarm_idx {turn.first_swarm + k};
        SubSwarm& swarm {swarms[swarm_idx]};
        if(swarm.part.needs_context){
            swarm.swarm_state.gbest_val = context.value[0];
        }

        context.overwritten_particle[swarm_idx] = NO_PARTICLE;
        const double exchanged_val {get_exchanged_best(swarms, context, swarm.part).value};
        if(exchanged_val < std::numeric_limits<double>::infinity()){
            context.overwritten_particle[swarm_idx] = choose_overwritten_particle(
                swarm.swarm_state,
                draw_exchange(wyrand::stream_start(seed), iteration, swarm_idx, swarms.size())
            );
        }
    }
}

/**
 * @brief Update the context from the global bests of the part swarms of a turn.
 *
 * If several swarms have improved the context, their values belong to different points, and nobody
 * has evaluated their new parts together. So the combined point is evaluated. If it is not better
 * than the best single improvement, only the latter is used. So the context never gets worse.
 *
 * @param evaluate_point Objective: double f(const double* point), in physical coordinates.
 * @return Number of evaluations: 0 or 1.
 */
template <typename EvaluatePoint>
size_t update_context(
    std::deque<SubSwarm>& swarms,
    const Turn& turn,
    SwarmContext& context,
    EvaluatePoint& evaluate_point
){
    //Part swarms that are better than the context, and the best of them (on a tie the first one).
    size_t improved {0};
    const SubSwarm* best {nullptr};
    for(size_t k = 0; k < turn.nswarms; ++k){
        const SubSwarm& swarm {swarms[turn.first_swarm + k]};
        const double value {swarm.swarm_state.gbest_val};
        if(!swarm.part.needs_context || !(value < context.value[0])){
            continue;
        }
        ++improved;
        if(!best || value < best->swarm_state.gbest_val){
            best = &swarm;
        }
    }
    if(improved == 0){
        return 0;
    }

    auto use_part_of = [&](const SubSwarm& swarm){
        context.replace_part(
            swarm.part,
            swarm.swarm_state.gbest_pos.data(),
            swarm.lo,
            swarm.hi
        );
    };
    const double old_value {context.value[0]};
    context.value[0] = best->swarm_state.gbest_val;
    if(improved == 1){
        use_part_of(*best);
    }
    else{
        const std::vector<double> old_position(context.position.begin(), context.position.end());
        const std::vector<double> old_physical(context.physical.begin(), context.physical.end());
        for(size_t k = 0; k < turn.nswarms; ++k){
            const SubSwarm& swarm {swarms[turn.first_swarm + k]};
            if(swarm.part.needs_context && swarm.swarm_state.gbest_val < old_value){
                use_part_of(swarm);
            }
        }
        const double combined_val {
            evaluate_point(static_cast<const double*>(context.physical.data()))
        };
        if(combined_val < context.value[0]){
            context.value[0] = combined_val;
        }
        else{
            std::copy(old_position.begin(), old_position.end(), context.position.begin());
            std::copy(old_physical.begin(), old_physical.end(), context.physical.begin());
            use_part_of(*best);
        }
    }

    //The global best of every part swarm is its part of the context, also if it was not used.
    for(size_t k = 0; k < turn.nswarms; ++k){
        SubSwarm& swarm {swarms[turn.first_swarm + k]};
        if(!swarm.part.needs_context){
            continue;
        }
        const double* position {&context.position[swarm.part.first_dim]};
        std::copy(
            position,
            position + swarm.part.ndims,
            swarm.swarm_state.gbest_pos.begin()
        );
        swarm.swarm_state.gbest_val = context.value[0];
    }
    return improved > 1 ? 1 : 0;
}

/**
 * @brief Finish a turn. Called from one thread, after all personal bests and global bests of its
 * swarms have been updated.
 *
 * @param successes For every swarm of the turn, the number of particles that improved, if the
 *                  inertia method uses it.
 * @param evaluate_point See update_context. Only called if several swarms move at the same time.
 * @return Number of evaluations.
 */
template <typename EvaluatePoint>
size_t finish_turn(
    std::deque<SubSwarm>& swarms,
    const Turn& turn,
    SwarmContext& context,
    int iteration,
    std::span<const size_t> successes,
    EvaluatePoint& evaluate_point
){
    for(size_t k = 0; k < turn.nswarms; ++k){
        SubSwarm& swarm {swarms[turn.first_swarm + k]};
        if(swarm.learning_state.uses_trials){
            finish_trials(swarm.swarm_state, swarm.learning_state);
        }
    }
    size_t evaluations {0};
    if(!context.value.empty()){
        evaluations = update_context(swarms, turn, context, evaluate_point);
    }
    for(size_t k = 0; k < turn.nswarms; ++k){
        SubSwarm& swarm {swarms[turn.first_swarm + k]};
        swarm.inertia_state.finish_iteration(
            iteration,
            swarm.swarm_state.pbest_val,
            swarm.swarm_state.gbest_val,
            successes[k]
        );
    }
    return evaluations;
}

/**
 * @brief The best point of all swarms so far, for the result and the console. Called from one
 * thread, after finish_turn.
 */
inline ReportedBest get_best_of_run(
    const std::deque<SubSwarm>& swarms,
    const SwarmContext& context
){
    //The full swarm, if there is one, is the last.
    const SubSwarm& last {swarms.back()};
    const ReportedBest best_of_last {get_reported_best(last.swarm_state, last.learning_state)};
    if(context.value.empty()){
        return best_of_last;
    }
    if(!last.part.needs_context && best_of_last.value < context.value[0]){
        return best_of_last;
    }
    return {context.value[0], context.position.data()};
}

/**
 * @brief Inertia weight of every iteration, if it is the same for all particles of the run.
 */
inline std::optional<std::vector<double>> collect_inertia_history(
    const std::deque<SubSwarm>& swarms
){
    const InertiaState& inertia_state {swarms.front().inertia_state};
    if(swarms.size() > 1 && is_adaptive(inertia_state.parameters.method)){
        return std::nullopt;
    }
    return inertia_state.collect_history();
}


//POINTS FOR THE OBJECTIVE. They always have all dimensions of the problem.

/**
 * @brief Move one particle and write the point to evaluate.
 *
 * Only this particle's data is modified, so different particles can be moved at the same time.
 *
 * @param particle The particle to move, see find_particle.
 * @param point Output: the point in physical coordinates, with all dimensions of the problem.
 */
inline void advance_particle(
    const std::deque<SubSwarm>& swarms,
    const TurnParticle& particle,
    const SwarmContext& context,
    int iteration,
    const PSOSettings& settings,
    double* point
){
    SubSwarm& swarm {*particle.swarm};
    const size_t particle_idx {particle.particle_idx};
    if(swarm.part.needs_context){
        std::copy(context.physical.begin(), context.physical.end(), point);
    }
    double* xphys {point + swarm.part.first_dim};
    update_particle(
        swarm.swarm_state,
        swarm.learning_state,
        particle_idx,
        iteration,
        swarm.inertia_state.get_inertia_weight(particle_idx, iteration),
        settings,
        swarm.lo,
        swarm.hi,
        xphys
    );

    //The exchange comes after the move, so that the exchanged position itself is evaluated. The
    //particle keeps its velocity.
    if(!context.overwritten_particle.empty()
       && particle_idx == context.overwritten_particle[particle.swarm_idx]){
        const double* exchanged {get_exchanged_best(swarms, context, swarm.part).position};
        double* pos {swarm.swarm_state.x(particle_idx)};
        for(size_t d = 0; d < swarm.part.ndims; ++d){
            pos[d] = exchanged[d];
            xphys[d] = swarm.lo[d] + pos[d] * (swarm.hi[d] - swarm.lo[d]);
        }
    }
}

/**
 * @brief Complete several positions of a part swarm to points with all dimensions.
 *
 * @param positions n positions in physical coordinates (row-major, n x part.ndims).
 * @param points Output: n points (row-major, n x dimensions of the problem).
 */
inline void complete_points(
    const SwarmPart& part,
    const SwarmContext& context,
    const double* positions,
    size_t n,
    double* points
){
    const size_t total_ndims {context.physical.size()};
    for(size_t k = 0; k < n; ++k){
        double* point {points + k * total_ndims};
        const double* position {positions + k * part.ndims};
        std::copy(context.physical.begin(), context.physical.end(), point);
        std::copy(position, position + part.ndims, point + part.first_dim);
    }
}


/**
 * @brief Check the settings and bounds of a run.
 *
 * The parameters of the inertia, learning and multi-swarm methods are checked separately, by
 * resolve_setup.
 *
 * @param lo Lower bounds in physical coordinates. Must have ndims values.
 * @param hi Upper bounds in physical coordinates. Must have ndims values.
 * @throws std::invalid_argument if a setting or bound is invalid.
 */
inline void validate_run(
    size_t ndims,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    const PSOSettings& settings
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
    if(settings.threads < 1){
        throw std::invalid_argument("threads must be at least 1!");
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

    //Requirements of the multi-swarm method.
    const MultiSwarmMethodInfo& multi_swarm {get_multi_swarm_info(settings.multi_swarm.method)};
    if(settings.particles < multi_swarm.min_particles){
        throw std::invalid_argument(
            "Multi-swarm method '" + multi_swarm.name + "' needs at least "
            + std::to_string(multi_swarm.min_particles) + " particles per swarm!"
        );
    }
    //A trial that is not shared would only be a part of a point, without the context it was
    //evaluated in.
    const bool keeps_trials {
        settings.learning.method == LearningMethod::Dimensional
        && settings.learning.share_trials.value_or(1.0) == 0.0
    };
    if(multi_swarm.has_parts && keeps_trials){
        throw std::invalid_argument(
            "Multi-swarm method '" + multi_swarm.name + "' does not support share_trials=off!"
        );
    }

    //Bounds.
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
}


/**
 * @brief Memory that run_engine reuses in every turn.
 */
struct EngineBuffers {
    //Points in physical coordinates (row-major, particles of a turn x dimensions of the problem),
    //and their objective values.
    std::vector<double> points;
    std::vector<double> fvals;
    //Trial positions of part swarms, before they are completed. Only used by learning methods with
    //trials.
    std::vector<double> trial_positions;
    //Learners of every thread, only used by learning methods with trials.
    std::vector<LearnerList> learner_lists;
    //For every swarm of a turn: particles that improved, if the inertia method uses this number.
    std::vector<size_t> successes;
};


/**
 * @brief The learn step of a turn, for learning methods with trials (LearningState::uses_trials).
 *
 * @param times The times of the objective are added.
 * @return Number of evaluations.
 *
 * See run_engine for the template parameters and the objective.
 */
template <bool Batch, typename Objective>
size_t run_learn_step(
    Objective& objective,
    std::deque<SubSwarm>& swarms,
    const Turn& turn,
    const SwarmContext& context,
    bool print_diagnostics,
    int threads,
    EngineBuffers& buffers,
    IterationTimes& times
){

    const size_t nparticles {swarms.front().swarm_state.nparticles};
    //The first swarm has the most dimensions of all part swarms.
    const size_t max_part_ndims {swarms.front().part.ndims};
    const size_t turn_particles {turn.nswarms * nparticles};
    const size_t total_ndims {buffers.points.size() / turn_particles};
    std::vector<double>& points {buffers.points};
    size_t trials {0};

    if constexpr(!Batch){
        double objective_s {0.0};
        //Every particle is a group of its own. Only some particles learn, and one that does takes
        //much longer, so free threads take the next particle (dynamic scheduling).
        #pragma omp parallel for schedule(dynamic) num_threads(threads) if(threads > 1) \
            reduction(+:trials, objective_s)
        for(size_t k = 0; k < turn_particles; ++k){
            const TurnParticle particle {find_particle(swarms, turn, nparticles, k)};
            SubSwarm& swarm {*particle.swarm};
            const bool needs_context {swarm.part.needs_context};
            double value {0.0};  //Value of the current trial.
            double* point {&points[k * total_ndims]};
            //A full swarm writes its trials directly to the points.
            double* position {
                needs_context ? &buffers.trial_positions[k * max_part_ndims] : point
            };
            auto evaluate = [&](
                const double* X,
                size_t n,  //Always 1.
                size_t /*dim*/,
                double* values
            ){
                if(needs_context){
                    complete_points(swarm.part, context, X, n, point);
                }
                if(!print_diagnostics){
                    values[0] = objective(static_cast<const double*>(point), total_ndims);
                    return true;
                }
                const auto t0 {Clock::now()};
                values[0] = objective(static_cast<const double*>(point), total_ndims);
                objective_s += seconds_between(t0, Clock::now());
                return true;
            };
            trials += learn_dimensions(
                swarm.learning_state,
                get_learn_input(swarm.swarm_state, swarm.lo, swarm.hi),
                particle.particle_idx,
                1,
                evaluate,
                position,
                &value,
                buffers.learner_lists[get_thread_index()]
            );
        }
        times.objective_s += objective_s;
    }
    else{
        //Every swarm is one group.
        for(size_t k = 0; k < turn.nswarms; ++k){
            SubSwarm& swarm {swarms[turn.first_swarm + k]};
            const bool needs_context {swarm.part.needs_context};
            auto evaluate = [&](
                const double* X,
                size_t n,
                size_t /*dim*/,
                double* values
            ){
                if(needs_context){
                    complete_points(swarm.part, context, X, n, points.data());
                }
                const auto t0 {Clock::now()};
                const double inner {
                    objective(static_cast<const double*>(points.data()), n, total_ndims, values)
                };
                const double call_s {seconds_between(t0, Clock::now())};
                times.evaluate_s += call_s;
                times.objective_s += inner >= 0.0 ? inner : call_s;
                return true;
            };
            trials += learn_dimensions(
                swarm.learning_state,
                get_learn_input(swarm.swarm_state, swarm.lo, swarm.hi),
                0,
                nparticles,
                evaluate,
                needs_context ? buffers.trial_positions.data() : points.data(),
                buffers.fvals.data(),
                buffers.learner_lists[0]
            );
        }
    }
    return trials;
}


/**
 * @brief One turn of an iteration:
 *  1. Move and evaluate all particles of its swarms. Learning methods with trials do their learn
 *     step before.
 *  2. On one thread: update the bests, the context and the inertia weights.
 *
 * @param turn The swarms that move: one, or all of them with parallel_swarms.
 * @param times The times of this turn are added.
 * @return Number of evaluations.
 *
 * See run_engine for the template parameters and the objective.
 */
template <bool Batch, typename Objective>
size_t run_turn(
    Objective& objective,
    std::deque<SubSwarm>& swarms,
    const Turn& turn,
    SwarmContext& context,
    int iteration,
    const PSOSettings& settings,
    int threads,
    EngineBuffers& buffers,
    IterationTimes& times
){

    const auto turn_start {Clock::now()};
    start_turn(swarms, turn, context, iteration, settings.seed);

    const size_t nparticles {settings.particles};
    const size_t turn_particles {turn.nswarms * nparticles};
    const size_t total_ndims {buffers.points.size() / turn_particles};
    const bool print_diagnostics {settings.diagnostics};
    std::vector<double>& points {buffers.points};
    std::vector<double>& fvals {buffers.fvals};
    std::fill(buffers.successes.begin(), buffers.successes.end(), 0);
    size_t* successes {buffers.successes.data()};

    //Learn step, once there are personal bests.
    size_t evaluations {0};
    const double evaluate_s_before {times.evaluate_s};
    if(swarms.front().learning_state.uses_trials && iteration > 0){
        evaluations += run_learn_step<Batch>(
            objective,
            swarms,
            turn,
            context,
            print_diagnostics,
            threads,
            buffers,
            times
        );
    }

    //Update the bests of one particle after its evaluation.
    auto record = [&](
        const TurnParticle& particle,
        double f_val,
        size_t& swarm_successes,
        size_t thread
    ){
        SubSwarm& swarm {*particle.swarm};
        record_evaluation(
            swarm.swarm_state,
            swarm.inertia_state,
            swarm.learning_state,
            particle.particle_idx,
            f_val,
            swarm_successes,
            swarm.intervals[thread]
        );
    };

    Clock::time_point evaluated;  //When the last particle was evaluated.
    if constexpr(!Batch){
        //Move and evaluate the particles. With static scheduling each thread gets one block of
        //consecutive particles, so threads rarely write to the same cache line. The branch with
        //diagnostics does the same work and also measures the time of each step.
        //
        //reduction gives each thread its own copy of the counters and adds them up at the end.
        //if(threads > 1) avoids the cost of starting OpenMP for serial runs.
        double update_acc {0.0}, objective_acc {0.0};
        #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1) \
            reduction(+:update_acc, objective_acc, successes[:turn.nswarms])
        for(size_t k = 0; k < turn_particles; ++k){
            const TurnParticle particle {find_particle(swarms, turn, nparticles, k)};
            size_t& swarm_successes {successes[particle.swarm_idx - turn.first_swarm]};
            double* point {&points[k * total_ndims]};
            if(print_diagnostics){
                //t0 to t1: move, t1 to t2: objective, after t2: personal best.
                const auto t0 {Clock::now()};
                advance_particle(swarms, particle, context, iteration, settings, point);
                const auto t1 {Clock::now()};
                const double f_val {objective(static_cast<const double*>(point), total_ndims)};
                const auto t2 {Clock::now()};
                fvals[k] = f_val;
                record(particle, f_val, swarm_successes, get_thread_index());
                update_acc += seconds_between(t0, t1) + seconds_between(t2, Clock::now());
                objective_acc += seconds_between(t1, t2);
            }
            else{
                advance_particle(swarms, particle, context, iteration, settings, point);
                const double f_val {objective(static_cast<const double*>(point), total_ndims)};
                fvals[k] = f_val;
                record(particle, f_val, swarm_successes, get_thread_index());
            }
        }
        evaluated = Clock::now();
        times.swarm_s += seconds_between(turn_start, evaluated);
        times.update_s += update_acc;
        times.objective_s += objective_acc;
    }
    else{
        //Move all particles, then evaluate them in one call.
        #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
        for(size_t k = 0; k < turn_particles; ++k){
            advance_particle(
                swarms,
                find_particle(swarms, turn, nparticles, k),
                context,
                iteration,
                settings,
                &points[k * total_ndims]
            );
        }
        const auto t_moved {Clock::now()};
        const double learn_evaluate_s {times.evaluate_s - evaluate_s_before};
        const double move_s {seconds_between(turn_start, t_moved) - learn_evaluate_s};
        times.swarm_s += move_s;
        times.update_s += move_s;

        const double inner {
            objective(
                static_cast<const double*>(points.data()),
                turn_particles,
                total_ndims,
                fvals.data()
            )
        };
        evaluated = Clock::now();
        const double call_s {seconds_between(t_moved, evaluated)};
        times.evaluate_s += call_s;
        //Without a measurement from the objective, use the duration of the whole call.
        times.objective_s += inner >= 0.0 ? inner : call_s;

        //Serial: comparing and copying is cheap next to a batch objective.
        for(size_t k = 0; k < turn_particles; ++k){
            const TurnParticle particle {find_particle(swarms, turn, nparticles, k)};
            record(particle, fvals[k], successes[particle.swarm_idx - turn.first_swarm], 0);
        }
    }
    evaluations += turn_particles;

    //Update the bests, then the context and the inertia weights of the next iteration. Unless
    //reads_other_bests is set, record_evaluation has already updated the personal bests.
    for(size_t k = 0; k < turn.nswarms; ++k){
        SubSwarm& swarm {swarms[turn.first_swarm + k]};
        if(swarm.learning_state.reads_other_bests){
            update_personal_bests(
                swarm.swarm_state,
                swarm.learning_state,
                {&fvals[k * nparticles], nparticles}
            );
        }
        if(swarm.learning_state.uses_intervals){
            finish_intervals(
                swarm.learning_state,
                swarm.intervals,
                swarm.lo.data(),
                swarm.hi.data()
            );
        }
        update_global_best(swarm.swarm_state);
    }

    //Parallel swarms: the evaluation of the combined point.
    double combined_s {0.0};
    auto evaluate_point = [&](const double* point){
        const auto t0 {Clock::now()};
        double value {0.0};
        if constexpr(Batch){
            objective(point, 1, total_ndims, &value);
        }
        else{
            value = objective(point, total_ndims);
        }
        combined_s += seconds_between(t0, Clock::now());
        return value;
    };
    evaluations += finish_turn(
        swarms,
        turn,
        context,
        iteration,
        buffers.successes,
        evaluate_point
    );
    (Batch ? times.evaluate_s : times.swarm_s) += combined_s;
    times.objective_s += combined_s;
    times.best_s += seconds_between(evaluated, Clock::now()) - combined_s;
    return evaluations;
}


/**
 * @brief The optimization loop behind run_pso and run_pso_batch.
 *
 * In every iteration, all swarms of the run take their turn (run_turn), one after the other or all
 * at the same time. Then the output of the iteration is written.
 *
 * @tparam Batch Which kind of objective is used:
 *      false : evaluates one point, see run_pso. Called from the threads that move the particles.
 *      true  : evaluates all particles of a turn, see run_pso_batch. Called from one thread.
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

    validate_run(ndims, lo, hi, settings);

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

    //State of the run: the swarms, and the context that part swarms share.
    const SwarmSetup setup {resolve_setup(settings, ndims)};
    SwarmContext context(setup.multi_swarm, ndims, nullptr);
    std::deque<SubSwarm> swarms {
        build_swarms(setup, lo, hi, static_cast<size_t>(threads), nullptr)
    };
    initialize_swarms(swarms, context, settings);
    if(is_reduced_to_comprehensive(settings.learning)){
        std::cerr << "Warning: Both ECLPSO parts are turned off, running CLPSO instead."
                  << std::endl;
    }

    const size_t swarms_per_turn {count_swarms_per_turn(setup.multi_swarm)};
    const size_t turn_particles {swarms_per_turn * nparticles};
    EngineBuffers buffers;
    buffers.points.resize(turn_particles * ndims);
    buffers.fvals.resize(turn_particles);
    buffers.successes.resize(swarms_per_turn);
    buffers.learner_lists.resize(static_cast<size_t>(threads));
    if(!context.value.empty() && swarms.front().learning_state.uses_trials){
        buffers.trial_positions.resize(turn_particles * swarms.front().part.ndims);
    }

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
        write_domain_csv(output_folder, lo, hi);
    }

    if(talk){
        print_start_banner(settings, ndims, threads, Batch, output_folder);
    }

    stats.setup_s = seconds_between(run_start, Clock::now());

    //Main loop.
    for(int iteration = 0; iteration < iterations; ++iteration){
        const auto iter_start {Clock::now()};
        IterationTimes times;
        size_t evaluations {0};
        double history_s {0.0};  //Writing the points, which has to happen after every turn.

        for(size_t first = 0; first < swarms.size(); first += swarms_per_turn){
            evaluations += run_turn<Batch>(
                objective,
                swarms,
                make_turn(swarms, first, swarms_per_turn),
                context,
                iteration,
                settings,
                threads,
                buffers,
                times
            );
            if(track_history){
                const auto t_history {Clock::now()};
                append_history(
                    history_file,
                    iteration,
                    swarms[first].part.first_particle,
                    buffers.points,
                    buffers.fvals,
                    ndims
                );
                history_s += seconds_between(t_history, Clock::now());
            }
        }
        const double best_val {get_best_of_run(swarms, context).value};
        result.loss_history.push_back(best_val);

        //Output of this iteration.
        const auto t_output {Clock::now()};
        const double elapsed_ms {1000.0 * seconds_between(iter_start, Clock::now())};
        //Every verbose_interval iterations, and always after the last one.
        if(settings.verbose && iteration > 0
           && (iteration % settings.verbose_interval == 0 || iteration == iterations - 1)){
            print_iteration_line(iteration, best_val, elapsed_ms);
        }

        //Add up the timings.
        times.output_s = history_s + seconds_between(t_output, Clock::now());
        add_iteration(stats, times, evaluations);
        add_iteration(window, times, evaluations);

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
    const ReportedBest best {get_best_of_run(swarms, context)};
    result.best_val = best.value;
    result.best_pos.resize(ndims);
    for(size_t d = 0; d < ndims; ++d){
        result.best_pos[d] = lo[d] + best.position[d] * (hi[d] - lo[d]);
    }
    result.inertia_history = collect_inertia_history(swarms);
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
 * With settings.threads > 1 the objective is called from several threads at once, so it must be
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
 * The objective is called once per iteration, always from the calling thread. Swarms that take
 * turns need one call each, and trials and parallel swarms additional ones. Suited to objectives
 * that are not thread safe, or that are faster on many points at once (e.g. vectorized numpy code).
 * settings.threads only affects how the particles are moved.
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
