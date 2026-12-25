/**
 * @file learning.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Learning methods of the particle swarm optimizer: which best positions a particle is
 * pulled towards.
 *
 * The velocity update has a cognitive and a social influence, each with its own target:
 *
 *      v = w v + acceleration1 r1 (learned - x) + acceleration2 r2 (social - x)
 *
 * A learning method decides what the two targets are:
 *
 *      Method          learned                          social
 *      Standard        the particle's personal best     the global best
 *      Comprehensive   a mix of personal bests          none
 *
 * Comprehensive is CLPSO (Liang et al. 2006). In every dimension a particle follows the personal
 * best of one particle, its exemplar for that dimension. The exemplar is either the particle itself
 * or the better of two other, randomly chosen particles. A particle keeps its exemplars until it
 * has failed to improve for refreshing_gap iterations, then it chooses new ones.
 *
 * Parallel runs: with CLPSO, particles read each other's personal bests, so these must not change
 * while particles move. Every iteration therefore has two phases:
 *
 *      parallel : refresh_exemplars, move and evaluate. Personal bests are only read.
 *      serial   : update the personal bests and call record_result
 *                 (pso_detail::update_personal_bests).
 *
 * In the parallel phase a particle only writes its own exemplars and counter, so results do not
 * depend on the number of threads or worker processes.
 *
 * README.md in this folder has the formulas, their source, and how to add a method.
 *
 * @version 0.1
 * @date 2026-12-25
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

/**
 * @brief The available learning methods.
 */
enum class LearningMethod {
    Standard,       //Personal best and global best.
    Comprehensive,  //CLPSO: personal bests of several particles, no global best.
};


/**
 * @brief Learning settings of a run, as given by the user.
 *
 * Empty parameters get the default of the method. Setting a parameter that the method does not use
 * is an error, see resolve_learning.
 *
 *      settings.learning = LearningMethod::Comprehensive;  //All parameters at their defaults.
 *      settings.learning.refreshing_gap = 5;
 */
struct LearningSettings {
    LearningMethod method {LearningMethod::Standard};

    //Parameters of Comprehensive.

    //Iterations without improvement after which a particle chooses new exemplars. Whole number,
    //at least 0.
    std::optional<double> refreshing_gap {};
    //Learning probability of the first and the last particle, in [0, 1]. The particles in between
    //get values in between, see LearningState::learning_probability.
    std::optional<double> pc_min {};
    std::optional<double> pc_max {};

    LearningSettings() = default;
    LearningSettings(LearningMethod method_)
        : method(method_){
    }
};


/**
 * @brief Learning settings with all defaults filled in, as used during a run.
 *
 * Contains only plain values, so that it can be stored in memory shared between processes.
 * Parameters that the method does not use are 0.
 */
struct LearningParameters {
    LearningMethod method {LearningMethod::Standard};
    double refreshing_gap {0.0};
    double pc_min {0.0};
    double pc_max {0.0};
};


/**
 * @brief Properties of a learning method: its name, its parameters and what it needs from the
 * optimizer.
 */
struct LearningMethodInfo {
    struct Parameter {
        std::string name;
        double default_value;
    };
    LearningMethod method;
    std::string name;
    std::vector<Parameter> parameters;
    size_t min_particles;  //Smallest number of particles the method works with.
    //Whether the method has a social influence. If not, acceleration2 has no effect.
    bool has_social_pull;
    //Whether particles have exemplars, which LearningState then stores and chooses.
    bool uses_exemplars;
    //Whether particles read each other's personal bests while they move. The optimizer then updates
    //the personal bests in a serial phase at the end of the iteration.
    bool reads_other_bests;
};

/**
 * @brief Properties of all learning methods, in the order of LearningMethod.
 */
const std::vector<LearningMethodInfo>& get_learning_methods();

/**
 * @brief Properties of one learning method.
 */
const LearningMethodInfo& get_learning_info(LearningMethod method);

/**
 * @brief Find a learning method by its name, e.g. "comprehensive".
 *
 * @throws std::invalid_argument if there is no method with this name.
 */
LearningMethod find_learning_method(const std::string& name);

/**
 * @brief Check the user's settings and fill in the defaults.
 *
 * @throws std::invalid_argument if a parameter is not used by the method, not finite, or out of
 * range.
 */
LearningParameters resolve_learning(const LearningSettings& settings);

/**
 * @brief The settings as text for console output, e.g. "standard" or
 * "comprehensive(refreshing_gap=7, pc_min=0.05, pc_max=0.5)".
 */
std::string describe_learning(const LearningSettings& settings);


/**
 * @brief Data that a learning method keeps during a run.
 *
 * All values are stored in one contiguous block of memory_size doubles, and the members below are
 * views into it. The block is either owned by this object or provided by the caller, e.g. in memory
 * shared between processes. The standard method needs no data, its views are empty.
 */
struct LearningState {
    LearningParameters parameters;
    size_t nparticles;
    size_t ndims;
    bool reads_other_bests;  //See LearningMethodInfo.
    std::vector<double> owned_memory;  //The block, if owned by this object. Otherwise empty.

    //Data of methods with exemplars. Integers are stored with 4 bytes to use less of the cache.

    //Probability that a particle learns from another particle in a dimension (Pc in the CLPSO
    //paper). One per particle, constant during the run.
    std::span<double> learning_probability;
    //Iterations since the particle last improved or chose new exemplars. One per particle.
    std::span<std::uint32_t> stuck_iterations;
    //Index of the particle to follow in each dimension, at particle_idx * ndims + d.
    std::span<std::uint32_t> exemplars;

    /**
     * @brief Set up the views without initializing the values, see initialize.
     *
     * @param shared_memory Existing block of memory_size doubles. It must outlive this object. If
     *                      nullptr, the object allocates its own block.
     */
    LearningState(
        const LearningParameters& parameters_,
        size_t nparticles_,
        size_t ndims_,
        double* shared_memory
    );

    //Not copyable: the views of a copy would still point into the original's memory.
    LearningState(const LearningState&) = delete;
    LearningState& operator=(const LearningState&) = delete;

    /**
     * @brief Number of doubles needed by the method. Each array starts on a new cache line.
     */
    static size_t memory_size(
        const LearningParameters& parameters,
        size_t nparticles,
        size_t ndims
    );

    /**
     * @brief Calculate the learning probabilities and reset the exemplars. Called once before a
     * run.
     */
    void initialize();

    /**
     * @brief Choose new exemplars for a particle if it is due. Called before the particle moves.
     *
     * The first exemplars are chosen in iteration 1, because there are no personal bests before.
     * Only this particle's data is modified, so different particles can be handled at the same
     * time.
     *
     * @param pbest_val Personal best value of every particle. Must not change during the call.
     * @param stream_start Start of the run's random stream (wyrand::stream_start).
     */
    void refresh_exemplars(
        size_t particle_idx,
        int iteration,
        std::span<const double> pbest_val,
        std::uint64_t stream_start
    ){
        //There are no personal bests yet.
        if(iteration == 0){
            return;
        }

        const bool is_first_choice {iteration == 1};
        const bool is_stuck {stuck_iterations[particle_idx] >= parameters.refreshing_gap};
        if(!is_first_choice && !is_stuck){
            return;
        }

        choose_exemplars(particle_idx, iteration, pbest_val, stream_start);
        stuck_iterations[particle_idx] = 0;
    }

    /**
     * @brief Choose an exemplar for every dimension of a particle, by the rules of CLPSO.
     *
     * See refresh_exemplars for the parameters.
     */
    void choose_exemplars(
        size_t particle_idx,
        int iteration,
        std::span<const double> pbest_val,
        std::uint64_t stream_start
    );

    /**
     * @brief Update the particle's count of iterations without improvement. Called in the serial
     * phase.
     *
     * @param improved Whether the particle improved its personal best in this iteration.
     */
    void record_result(size_t particle_idx, bool improved){
        //Empty for methods without exemplars.
        if(stuck_iterations.empty()){
            return;
        }
        if(improved){
            stuck_iterations[particle_idx] = 0;
        }
        else{
            ++stuck_iterations[particle_idx];
        }
    }
};
