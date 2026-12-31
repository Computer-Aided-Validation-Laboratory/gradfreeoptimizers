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
 *      Method                  learned                          social
 *      Standard                the particle's personal best     the global best
 *      Comprehensive           a mix of personal bests          none
 *      EnhancedComprehensive   a mix of personal bests          none
 *      Dimensional             an improved personal best        the global best
 *
 * Comprehensive is CLPSO (Liang et al. 2006). In every dimension a particle follows the personal
 * best of one particle, its exemplar for that dimension. The exemplar is either the particle itself
 * or the better of two other, randomly chosen particles. A particle keeps its exemplars until it
 * has failed to improve for refreshing_gap iterations, then it chooses new ones.
 *
 * EnhancedComprehensive is ECLPSO (Yu and Zhang 2014). It adds two parts to CLPSO, and each can be
 * switched off:
 *      Perturbation          A dimension is exploited while the personal bests of all particles lie
 *                            close together in it. There, a random perturbation is added to the
 *                            target, and the inertia weight is fixed.
 *      Ranked probabilities  Particles with a good personal best learn less from others. The more
 *                            dimensions have been exploited, the more the others learn.
 *
 * Dimensional is the dimensional learning strategy, DLS (Xu et al. 2019). Before a particle moves,
 * it tries for every dimension whether the coordinate of the global best improves its personal
 * best, see dimensional.hpp. This learn step evaluates the objective, so an iteration has more
 * evaluations than particles. A trial that is better than the global best replaces it, unless
 * share_trials is switched off. The best trial counts for the result of the run in both cases, and
 * trials never change a personal best.
 *
 * Parallel runs: with both CLPSO methods, particles read each other's personal bests, so these must
 * not change while particles move. Every iteration therefore has two phases:
 *
 *      parallel : refresh_exemplars, move and evaluate. Personal bests are only read.
 *      serial   : update the personal bests and call record_result
 *                 (pso_detail::update_personal_bests), then update_exploitation.
 *
 * With DLS, a particle only reads its own personal best and the global best, which never changes
 * during the parallel phase. Its personal best can be updated right after the evaluation.
 *
 * In the parallel phase a particle only writes its own exemplars and counter, so results do not
 * depend on the number of threads or worker processes. Every new learning method must keep to this
 * rule: read only what stays unchanged in this phase, and write only the particle's own data.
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

#include "best_intervals.hpp"

/**
 * @brief The available learning methods.
 */
enum class LearningMethod {
    Standard,               //Personal best and global best.
    Comprehensive,          //CLPSO: personal bests of several particles, no global best.
    EnhancedComprehensive,  //ECLPSO: CLPSO with a perturbation and ranked probabilities.
    Dimensional,            //DLS: improved personal best and global best.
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

    //Parameters of both CLPSO methods.

    //Iterations without improvement after which a particle chooses new exemplars. Whole number,
    //at least 0.
    std::optional<double> refreshing_gap {};
    //Lowest and highest learning probability, in [0, 1]. The first particle gets the lowest and the
    //last one the highest, see LearningState::get_learning_probability. pc_max is not used with
    //ranked_probabilities.
    std::optional<double> pc_min {};
    std::optional<double> pc_max {};

    //Parameters of EnhancedComprehensive. The two switches are true (1) or false (0), and on by
    //default. With both off, the run is a run of Comprehensive.

    //Switch: perturb the targets in exploited dimensions.
    std::optional<double> perturbation {};
    //Inertia weight in exploited dimensions, instead of the one of the inertia method. At least 0.
    std::optional<double> perturbation_inertia {};
    //Standard deviation of the perturbation coefficient. At least 0.
    std::optional<double> perturbation_std {};

    //Switch: assign the learning probabilities by the rank of the personal bests.
    std::optional<double> ranked_probabilities {};
    //Highest learning probability while no dimension has been exploited, and once all of them have.
    //pc_min <= pc_max_start <= pc_max_end <= 1.
    std::optional<double> pc_max_start {};
    std::optional<double> pc_max_end {};

    //A dimension is exploited while the interval of all personal bests is at most exploit_ratio
    //times as wide as the search range, in [0, 1]. The paper uses 0.01.
    std::optional<double> exploit_ratio {};
    //Additional limit for the width of the interval, in physical coordinates. At least 0. Empty: no
    //limit.
    std::optional<double> exploit_bound {};

    //Parameter of Dimensional.

    //Switch, on by default: a trial that is better than the global best replaces it.
    std::optional<double> share_trials {};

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
    double perturbation {0.0};
    double perturbation_inertia {0.0};
    double perturbation_std {0.0};
    double ranked_probabilities {0.0};
    double pc_max_start {0.0};
    double pc_max_end {0.0};
    double exploit_ratio {0.0};
    double exploit_bound {0.0};
    double share_trials {0.0};
};


/**
 * @brief When a parameter of a learning method has an effect. Setting it otherwise is an error.
 */
enum class ParameterUse {
    Always,
    WithPerturbation,           //Only if the switch perturbation is on.
    WithRankedProbabilities,    //Only if the switch ranked_probabilities is on.
    WithFixedProbabilities,     //Only if the switch ranked_probabilities is off.
};


/**
 * @brief Properties of a learning method: its name, its parameters and what it needs from the
 * optimizer.
 */
struct LearningMethodInfo {
    struct Parameter {
        std::string name;
        double default_value;  //Infinity stands for "no limit".
        ParameterUse use {ParameterUse::Always};
        bool is_switch {false};  //Whether the parameter is true (1) or false (0).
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
    //Whether the method needs the intervals of the personal bests, see
    //LearningState::update_exploitation.
    bool uses_intervals;
    //Whether particles evaluate trial positions before they move, see dimensional.hpp.
    bool uses_trials;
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
 * @brief Whether the settings ask for EnhancedComprehensive with both of its parts switched off.
 * The run then uses Comprehensive, which is the same without the additional work.
 */
bool is_reduced_to_comprehensive(const LearningSettings& settings);

/**
 * @brief Check the user's settings and fill in the defaults.
 *
 * @return The parameters of the run. The method is Comprehensive if is_reduced_to_comprehensive.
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
    bool uses_intervals;     //See LearningMethodInfo.
    bool uses_trials;        //See LearningMethodInfo.
    std::vector<double> owned_memory;  //The block, if owned by this object. Otherwise empty.

    //Data of methods with exemplars. Integers are stored with 4 bytes to use less of the cache.

    //Probability that a particle learns from another particle in a dimension (Pc in the CLPSO
    //paper). One per particle, constant during the run. Empty with ranked_probabilities.
    std::span<double> learning_probability;
    //Iterations since the particle last improved or chose new exemplars. One per particle. Also
    //used by Dimensional, where a particle learns when it is 0.
    std::span<std::uint32_t> stuck_iterations;
    //Index of the particle to follow in each dimension, at particle_idx * ndims + d.
    std::span<std::uint32_t> exemplars;

    //Data of EnhancedComprehensive, updated in the serial phase by update_exploitation.

    //Middle of the interval of all personal bests. One per dimension.
    std::span<double> interval_center;
    //Whether the dimension is exploited now (1 or 0). One per dimension.
    std::span<std::uint32_t> is_exploited;
    //Whether the dimension has ever been exploited (1 or 0). One per dimension.
    std::span<std::uint32_t> was_exploited;
    //Highest learning probability at the moment, for ranked_probabilities. One element.
    std::span<double> current_pc_max;
    //Particle indices from the best to the worst personal best, and the place of every particle in
    //that order. One per particle. Only for large swarms with ranked_probabilities, see
    //sort_personal_bests.
    std::span<std::uint32_t> ranking;
    std::span<std::uint32_t> rank;

    //Data of Dimensional.

    //Exemplar of each particle in unit hypercube coordinates, at particle_idx * ndims + d.
    std::span<double> exemplar_pos;
    //Objective value of each particle's exemplar.
    std::span<double> exemplar_val;
    //Best trial position of the run (ndims values) and its value (one element). Updated in the
    //serial phase by update_best_trial.
    std::span<double> best_trial_pos;
    std::span<double> best_trial_val;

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
     * @brief Calculate the learning probabilities, and reset the exemplars and the exploitation.
     * Called once before a run.
     */
    void initialize();

    /**
     * @brief Update the best trial of the run from the exemplars. Called in the serial phase, only
     * if uses_trials.
     *
     * An exemplar is the best of its particle's trials, so the other trials do not matter. On equal
     * values the earlier trial is kept, then the lowest particle index.
     */
    void update_best_trial();

    /**
     * @brief Probability that a particle learns from another particle in a dimension.
     *
     * The probability rises from pc_min for the first particle to the highest value for the last
     * one. The order is the index of the particles, or the rank of their personal bests with
     * ranked_probabilities.
     *
     * @param pbest_val Personal best value of every particle.
     */
    double get_learning_probability(
        size_t particle_idx,
        std::span<const double> pbest_val
    ) const;

    /**
     * @brief Find the exploited dimensions of the next iteration. Called in the serial phase, only
     * if uses_intervals.
     *
     * @param intervals Intervals of all personal bests, in unit hypercube coordinates.
     * @param search_lo Lower bounds in physical coordinates (ndims values).
     * @param search_hi Upper bounds in physical coordinates (ndims values).
     */
    void update_exploitation(
        const BestIntervals& intervals,
        const double* search_lo,
        const double* search_hi
    );

    /**
     * @brief Rank all particles by their personal best. Called in the serial phase, only if ranking
     * is not empty.
     *
     * Small swarms do not need this: there, get_learning_probability determines the rank of a
     * particle when it is needed.
     *
     * @param pbest_val Personal best value of every particle.
     */
    void sort_personal_bests(std::span<const double> pbest_val);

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
     * @brief Update the particle's count of iterations without improvement. Called when its
     * personal best is updated.
     *
     * @param improved Whether the particle improved its personal best in this iteration.
     */
    void record_result(size_t particle_idx, bool improved){
        //Empty for methods that do not count.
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
