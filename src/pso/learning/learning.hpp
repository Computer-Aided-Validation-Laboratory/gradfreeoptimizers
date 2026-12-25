/**
 * @file learning.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Learning method of the particle swarm optimizer (header): which bests a particle is pulled
 * towards.
 *
 * Every method fills the same two slots of the velocity update (pso_detail::move_particle in
 * pso.hpp):
 *
 *      v = w v + acceleration1 r1 (learn from - x) + acceleration2 r2 (social pull - x)
 *
 *      Standard      : learns from its own best,               social pull = global best.
 *      Comprehensive : learns from a mix of personal bests,    no social pull.
 *
 * Comprehensive is CLPSO (Liang et al. 2006).
 *
 * The formulas, their source and how to add a method, hybrid or topology: README.md in this folder.
 *
 * CLPSO: in every dimension d, particle i follows the personal best of one particle, its exemplar
 * for d. That is either itself or the winner of a small tournament between two others. It keeps its
 * exemplars until it failed to improve refreshing_gap times, then chooses new ones.
 *
 * Who writes what, and when. A particle now reads the personal bests of others, so nobody may
 * change them while particles move:
 *
 *      parallel : refresh_exemplars, move, evaluate. The personal bests are only read.
 *      serial   : the personal bests are updated, and record_result is called
 *                 (pso_detail::update_personal_bests).
 *
 * In the parallel part a particle only writes its own exemplars and counter. So a run is bit for
 * bit the same on any number of threads and worker processes.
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
 * @brief What a particle learns from.
 */
enum class LearningMethod {
    Standard,  //Its own best and the global best.
    //CLPSO: the personal bests of several particles, a different one in every dimension.
    Comprehensive,
};


/**
 * @brief The learning settings of a run, as the user gives them.
 *
 * A parameter that is left empty gets the method's default. Setting one the method does not use is
 * an error, see resolve_learning.
 *      settings.learning = LearningMethod::Comprehensive;      //All defaults.
 *      settings.learning.refreshing_gap = 5;
 */
struct LearningSettings {
    LearningMethod method {LearningMethod::Standard};

    //Comprehensive: iterations without improvement before new exemplars. Whole number >= 0.
    std::optional<double> refreshing_gap {};
    //Comprehensive: learning probability of the first particle ...
    std::optional<double> pc_min {};
    //... and of the last one. In [0, 1].
    std::optional<double> pc_max {};

    LearningSettings() = default;
    LearningSettings(LearningMethod method_)
        : method(method_){
    }
};


/**
 * @brief The settings with every value filled in. Plain numbers, so worker processes can read it
 * from shared memory.
 *
 * Parameters the method does not use are 0.
 */
struct LearningParameters {
    LearningMethod method {LearningMethod::Standard};
    double refreshing_gap {0.0};
    double pc_min {0.0};
    double pc_max {0.0};
};


/**
 * @brief Name, parameters and default values of a method, and what it needs from the optimizer.
 */
struct LearningMethodInfo {
    struct Parameter {
        std::string name;
        double default_value;
    };
    LearningMethod method;
    std::string name;
    std::vector<Parameter> parameters;
    size_t min_particles;  //Smallest swarm the method works with.
    //Whether the second slot is filled. If not, acceleration2 has no effect.
    bool has_social_pull;
    //Whether every particle keeps exemplars, chosen by the rules of CLPSO (LearningState).
    bool uses_exemplars;
    //Whether particles read the personal bests of others while they move. If so, those are only
    //updated once every particle is done, serially at the end of the iteration.
    bool reads_other_bests;
};

/**
 * @brief Every method with its parameters and defaults, in the order of LearningMethod.
 *
 * The only place that holds them.
 */
const std::vector<LearningMethodInfo>& get_learning_methods();

/**
 * @brief The row of a method in get_learning_methods.
 */
const LearningMethodInfo& get_learning_info(LearningMethod method);

/**
 * @brief Find a method by its name.
 *
 * @param name For example "comprehensive".
 * @return The method.
 * @throws std::invalid_argument if there is no such method. The message lists all names.
 */
LearningMethod find_learning_method(const std::string& name);

/**
 * @brief Check the user's settings and fill in the method's defaults.
 *
 * Called before the run, never inside the loop.
 *
 * @param settings What the user asked for. Empty parameters get their default.
 * @return Every parameter of the method as a plain number.
 * @throws std::invalid_argument if a parameter is not used by the method, not finite, or out of its
 * range.
 */
LearningParameters resolve_learning(const LearningSettings& settings);

/**
 * @brief The settings as text, for the banner and for printing. Has no effect on a run.
 *
 * @return For example standard or comprehensive(refreshing_gap=7, pc_min=0.05, pc_max=0.5).
 */
std::string describe_learning(const LearningSettings& settings);


/**
 * @brief What the learning method remembers during a run.
 *
 * Like the swarm (GBSwarmTopology) and the inertia weights (InertiaState), the numbers live in one
 * block of memory_size doubles, which is either owned or shared by several worker processes
 * (pso_workers.hpp). The members below are views into it. The standard method needs no memory at
 * all.
 */
struct LearningState {
    LearningParameters parameters;
    size_t nparticles;
    size_t ndims;
    bool reads_other_bests;  //See LearningMethodInfo.
    //The numbers if this program owns them. Empty if they are in shared memory.
    std::vector<double> owned_memory;

    //Only for methods that use exemplars, otherwise empty. Particle numbers take 4 bytes instead of
    //8, so twice as many fit into the cache.

    //Pc: the chance to learn from another particle in a dimension. One per particle, never changes.
    std::span<double> learning_probability;
    //Iterations without improvement since the last one or the last refresh. One per particle.
    std::span<std::uint32_t> stuck_iterations;
    //Which particle's best to follow. Flattened index = particle_idx * ndims + d.
    std::span<std::uint32_t> exemplars;

    /**
     * @brief Divide the memory into the parts the method needs. Calculates nothing, see initialize.
     *
     * @param shared_memory memory_size doubles shared by several processes, used as they are.
     * nullptr: own the memory.
     */
    LearningState(
        const LearningParameters& parameters_,
        size_t nparticles_,
        size_t ndims_,
        double* shared_memory
    );

    //The views point into this object's own memory, so it must not be copied.
    LearningState(const LearningState&) = delete;
    LearningState& operator=(const LearningState&) = delete;

    /**
     * @brief Number of doubles a method needs, rounded up so that every part starts on a new cache
     * line.
     */
    static size_t memory_size(
        const LearningParameters& parameters,
        size_t nparticles,
        size_t ndims
    );

    /**
     * @brief BEFORE THE RUN: calculate the learning probabilities and reset the rest.
     */
    void initialize();

    /**
     * @brief PARALLEL PART: give a particle new exemplars if it is stuck. Call it before the
     * particle moves.
     *
     * Every particle gets its first exemplars in iteration 1, the first with a velocity update and
     * with known bests. Only writes this particle's data.
     *
     * @param pbest_val Personal best value of every particle. Must not change while particles move.
     * @param stream_start Start of the run's random stream (wyrand::stream_start).
     */
    void refresh_exemplars(
        size_t particle_idx,
        int iteration,
        std::span<const double> pbest_val,
        std::uint64_t stream_start
    ){
        //No bests are known yet.
        if(iteration == 0){
            return;
        }

        //In iteration 1 everybody chooses for the first time, later only a stuck particle does.
        const bool is_first_choice {iteration == 1};
        const bool is_stuck {stuck_iterations[particle_idx] >= parameters.refreshing_gap};
        if(!is_first_choice && !is_stuck){
            return;
        }

        choose_exemplars(particle_idx, iteration, pbest_val, stream_start);
        stuck_iterations[particle_idx] = 0;
    }

    /**
     * @brief Choose the particle to follow in every dimension, by the rules of CLPSO. See
     * refresh_exemplars.
     */
    void choose_exemplars(
        size_t particle_idx,
        int iteration,
        std::span<const double> pbest_val,
        std::uint64_t stream_start
    );

    /**
     * @brief SERIAL PART: count the iterations a particle has been stuck for.
     *
     * @param improved Whether the particle improved its personal best in this iteration.
     */
    void record_result(size_t particle_idx, bool improved){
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
