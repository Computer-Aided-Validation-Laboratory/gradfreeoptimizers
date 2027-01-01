/**
 * @file inertia.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Inertia weight methods of the particle swarm optimizer.
 *
 * The inertia weight w scales the previous velocity in the velocity update (v = w v + ...). Large
 * values make the swarm explore, small values make it converge. There are two groups of methods:
 *
 *  1. Known before the run (Constant, Linear, ..., ChaoticRandom). InertiaState::initialize
 *     calculates the weights of all iterations.
 *  2. Adaptive (SuccessRate, GlobalBest, IterationFitness, Rank). The weights of the next iteration
 *     are calculated from the state of the swarm, in two steps:
 *       record_value     : called for every evaluated particle, possibly from several threads.
 *       finish_iteration : called once per iteration, from one thread.
 *
 * The weights do not depend on the number of threads or worker processes. Floating-point sums
 * depend on the order of the additions, so they are only calculated in finish_iteration, in the
 * order of the particles.
 *
 * README.md in this folder has the formulas, advice on when to use which method, and the steps to
 * add a method.
 *
 * @version 0.1
 * @date 2026-12-24
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "../method_settings.hpp"

/**
 * @brief The available inertia weight methods.
 */
enum class InertiaMethod {
    //Known before the run, the same weight for all particles.
    Constant,
    Linear,
    Exponential1,
    Exponential2,
    ExponentialRegulated,
    Logarithmic,
    Oscillating,
    Random,
    ChaoticLinear,
    ChaoticRandom,
    //Adaptive, the same weight for all particles.
    SuccessRate,
    GlobalBest,
    //Adaptive, a separate weight for each particle.
    IterationFitness,
    Rank,
};


/**
 * @brief Inertia settings of a run, as given by the user.
 *
 * Empty parameters get the default of the method. Setting a parameter that the method does not use
 * is an error, see resolve_inertia.
 *
 *      settings.inertia = 0.7;                    //Constant weight.
 *      settings.inertia = InertiaMethod::Linear;  //All parameters at their defaults.
 *      settings.inertia.w_start = 0.8;
 */
struct InertiaSettings {
    InertiaMethod method {InertiaMethod::Constant};

    //Constant: the weight.
    std::optional<double> weight {};
    //Weight at the start and at the end of the run. w_start may be smaller than w_end.
    std::optional<double> w_start {};
    std::optional<double> w_end {};
    //Smallest and largest weight.
    std::optional<double> w_min {};
    std::optional<double> w_max {};
    //ExponentialRegulated: d1 lowers the whole curve, d2 sets how fast it falls.
    std::optional<double> d1 {};
    std::optional<double> d2 {};
    //Oscillating: the weight goes through k + 1.5 waves. Whole number >= 0.
    std::optional<double> k {};
    //Oscillating: fraction of the run with oscillations, in (0, 1]. The weight is w_min afterwards.
    std::optional<double> oscillating_fraction {};
    //GlobalBest: largest possible weight.
    std::optional<double> offset {};
    //IterationFitness: weight without corrections (w_initial), how much it is lowered when the
    //particle improves quickly (alpha), and raised when the swarm has contracted (beta).
    std::optional<double> w_initial {};
    std::optional<double> alpha {};
    std::optional<double> beta {};

    InertiaSettings() = default;
    InertiaSettings(double constant_weight)
        : weight(constant_weight){
    }
    InertiaSettings(InertiaMethod method_)
        : method(method_){
    }
};


/**
 * @brief Inertia settings with all defaults filled in, as used during a run.
 *
 * Contains only plain values, so that it can be stored in memory shared between processes.
 * Parameters that the method does not use are 0.
 */
struct InertiaParameters {
    InertiaMethod method {InertiaMethod::Constant};
    double weight {0.0};
    double w_start {0.0};
    double w_end {0.0};
    double w_min {0.0};
    double w_max {0.0};
    double d1 {0.0};
    double d2 {0.0};
    double k {0.0};
    double oscillating_fraction {0.0};
    double offset {0.0};
    double w_initial {0.0};
    double alpha {0.0};
    double beta {0.0};
};


/**
 * @brief Name, parameters and default values of an inertia method.
 */
struct InertiaMethodInfo {
    InertiaMethod method;
    std::string name;
    std::vector<MethodParameter> parameters;
};

/**
 * @brief All inertia methods with their parameters and defaults, in the order of InertiaMethod.
 */
const std::vector<InertiaMethodInfo>& get_inertia_methods();

/**
 * @brief Name, parameters and default values of one inertia method.
 */
const InertiaMethodInfo& get_inertia_info(InertiaMethod method);

/**
 * @brief The members of InertiaSettings and InertiaParameters by name.
 */
const std::vector<ParameterField<InertiaSettings, InertiaParameters>>& get_inertia_fields();

/**
 * @brief Whether the weights depend on the state of the swarm. If not, they are known before the
 * run.
 */
bool is_adaptive(InertiaMethod method);

/**
 * @brief Find an inertia method by its name, e.g. "linear".
 *
 * @throws std::invalid_argument if there is no method with this name.
 */
InertiaMethod find_inertia_method(const std::string& name);

/**
 * @brief Check the user's settings and fill in the defaults.
 *
 * @throws std::invalid_argument if a parameter is not used by the method, not finite, or out of
 * range.
 */
InertiaParameters resolve_inertia(const InertiaSettings& settings);

/**
 * @brief The settings as text for console output, e.g. "0.729" for a constant weight or
 * "linear(w_start=0.9, w_end=0.4)".
 */
std::string describe_inertia(const InertiaSettings& settings);


/**
 * @brief Similarity of two objective values: the smaller magnitude divided by the larger one.
 *
 * The result is always in [0, 1]: 1 for equal values (including two zeros) and 0 for values of
 * opposite sign. For positive values it is min / max. Used instead of the plain ratio, which can
 * take any value for objectives with negative values.
 */
inline double calc_bounded_ratio(double a, double b){
    if(a == b){
        return 1.0;
    }
    if((a < 0.0) != (b < 0.0)){
        return 0.0;
    }
    const double size_a {std::abs(a)};
    const double size_b {std::abs(b)};
    return size_a < size_b ? size_a / size_b : size_b / size_a;
}


/**
 * @brief The inertia weights of a run, and the data needed to calculate them.
 *
 * All values are stored in one contiguous block of memory_size doubles, and the members below are
 * views into it. The block is either owned by this object or provided by the caller, e.g. in memory
 * shared between processes. Views that the method does not need are empty.
 */
struct InertiaState {

    //Entry of the ranking used by the Rank method.
    struct Ranked {
        double value;  //Personal best value.
        std::uint64_t particle_idx;
    };

    InertiaParameters parameters;
    size_t nparticles;
    bool uses_values;                  //Whether the method needs record_value to be called.
    std::vector<double> owned_memory;  //The block, if owned by this object. Otherwise empty.

    //Methods with the same weight for all particles: one weight per iteration. NaN for iteration 0,
    //which has no velocity update.
    std::span<double> inertia_per_iteration;

    //IterationFitness and Rank: the weight of a particle is
    //common_inertia[0] + particle_inertia[particle_idx].
    //The first part depends on the whole swarm and is set in finish_iteration.
    std::span<double> common_inertia;    //One element.
    std::span<double> particle_inertia;  //One element per particle.

    std::span<double> values;    //IterationFitness: objective value of every particle.
    std::span<Ranked> ranking;   //Rank: all particles, best first.
    std::span<Ranked> improved;  //Rank: temporary storage for particles that improved.

    /**
     * @brief Set up the views without initializing the values, see initialize.
     *
     * @param shared_memory Existing block of memory_size doubles. It must outlive this object. If
     *                      nullptr, the object allocates its own block.
     */
    InertiaState(
        const InertiaParameters& parameters_,
        size_t nparticles_,
        int iterations,
        double* shared_memory
    );

    //Not copyable: the views of a copy would still point into the original's memory.
    InertiaState(const InertiaState&) = delete;
    InertiaState& operator=(const InertiaState&) = delete;

    /**
     * @brief Number of doubles needed by the method. Each array starts on a new cache line.
     */
    static size_t memory_size(
        const InertiaParameters& parameters,
        size_t nparticles,
        int iterations
    );

    /**
     * @brief Calculate the weights that are known before the run, or the starting values of
     * adaptive methods. Called once before a run.
     *
     * @param seed Seed of the run.
     */
    void initialize(unsigned long long seed);

    /**
     * @brief Inertia weight of a particle in an iteration. Not defined for iteration 0, which has
     * no velocity update.
     */
    double get_inertia_weight(size_t particle_idx, int iteration) const {
        if(particle_inertia.empty()){
            return inertia_per_iteration[static_cast<size_t>(iteration)];
        }
        return common_inertia[0] + particle_inertia[particle_idx];
    }

    /**
     * @brief Process the objective value of one particle. Only needed if uses_values is true, and
     * must be called before the particle's personal best is updated.
     *
     * Different particles can be processed at the same time if every thread has its own counter.
     *
     * @param f_val Objective value of the particle in this iteration.
     * @param previous_best Personal best value of the particle before this iteration.
     * @param successes Counter of particles that improved their personal best.
     */
    void record_value(
        size_t particle_idx,
        double f_val,
        double previous_best,
        size_t& successes
    ){
        switch(parameters.method){
            case InertiaMethod::SuccessRate:
                if(f_val < previous_best){
                    ++successes;
                }
                break;
            case InertiaMethod::IterationFitness: {
                values[particle_idx] = f_val;
                //Evolution speed: 1 without improvement, and smaller the larger the improvement.
                //The first evaluation has nothing to compare with and counts as no improvement.
                const double best {f_val < previous_best ? f_val : previous_best};
                const double speed {
                    std::isfinite(previous_best) ? calc_bounded_ratio(best, previous_best) : 1.0
                };
                particle_inertia[particle_idx] = -parameters.alpha * (1.0 - speed);
                break;
            }
            default:
                break;
        }
    }

    /**
     * @brief Calculate the weights of the next iteration. Called from one thread, after the
     * personal and global bests have been updated.
     *
     * @param iteration The iteration that just ended.
     * @param pbest_val Personal best value of every particle.
     * @param gbest_val Global best value.
     * @param successes Number of particles that improved, summed over all threads or workers.
     */
    void finish_iteration(
        int iteration,
        std::span<const double> pbest_val,
        double gbest_val,
        size_t successes
    );

    /**
     * @brief Inertia weight of every iteration, with NaN for iteration 0.
     *
     * @return Empty for methods with a separate weight for each particle.
     */
    std::optional<std::vector<double>> collect_history() const {
        if(!particle_inertia.empty()){
            return std::nullopt;
        }
        return std::vector<double>(inertia_per_iteration.begin(), inertia_per_iteration.end());
    }
};
