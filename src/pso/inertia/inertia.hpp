/**
 * @file inertia.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Inertia weight of the particle swarm optimizer (header): every way to set w in
 * v = w v + ...
 *
 * The methods, their formulas and when to use them: README.md in this folder. There are two kinds:
 *
 *  1. Known before the run (constant, linear, ..., chaotic_random). InertiaState::initialize
 *     calculates the inertia weight of every iteration, random numbers included. The loop only
 *     reads them.
 *  2. Depends on the swarm (success_rate, global_best, iteration_fitness, rank). The inertia
 *     weights of the next iteration are calculated from this one, in two parts:
 *       record_value     : parallel, for every evaluated particle, by whoever evaluated it.
 *       finish_iteration : serial, once per iteration, after the global best.
 *
 * Every method computes and stores only what it needs: each of these functions has a switch on the
 * method.
 *
 * The inertia weights are the same on any number of threads and worker processes, bit for bit.
 * Whole numbers may be added up in any order, so successes are counted per thread or worker. Sums
 * of doubles depend on the order, so they are always done serially, in the order of the particles.
 *
 * Adding a method: a value in InertiaMethod, a row in METHODS and a case in the switches it needs
 * (inertia.cpp), its name in gfo/inertia_settings.py, and its formula in tests/reference_inertia.py
 * and the README. The README lists every step, also those for a new parameter.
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

/**
 * @brief How the inertia weight is set.
 */
enum class InertiaMethod {
    //Known before the run.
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
    //Depends on the swarm: one inertia weight for all particles.
    SuccessRate,
    GlobalBest,
    //Depends on the swarm: every particle has its own inertia weight.
    IterationFitness,
    Rank,
};


/**
 * @brief The inertia settings of a run, as the user gives them.
 *
 * A parameter that is left empty gets the method's default. Setting one the method does not use is
 * an error, see resolve_inertia.
 *      settings.inertia = 0.7;                                 //Constant.
 *      settings.inertia = InertiaMethod::Linear;               //All defaults.
 *      settings.inertia.w_start = 0.8;
 */
struct InertiaSettings {
    InertiaMethod method {InertiaMethod::Constant};

    std::optional<double> weight {};   //Constant: the inertia weight itself.
    std::optional<double> w_start {};  //Inertia weight at the start of the run ...
    //... and at its end. w_start < w_end gives an increasing inertia weight.
    std::optional<double> w_end {};
    std::optional<double> w_min {};  //Smallest ...
    std::optional<double> w_max {};  //... and largest inertia weight.
    std::optional<double> d1 {};     //ExponentialRegulated: lowers the whole curve.
    std::optional<double> d2 {};     //ExponentialRegulated: how fast it falls.
    //Oscillating: a whole number >= 0. The inertia weight goes through k + 1.5 waves.
    std::optional<double> k {};
    //Oscillating: part of the run that oscillates. After it the inertia weight is w_min.
    std::optional<double> oscillating_fraction {};
    std::optional<double> offset {};  //GlobalBest: the largest inertia weight.
    //IterationFitness: inertia weight without any correction.
    std::optional<double> w_initial {};
    //IterationFitness: how much a fast improvement lowers the inertia weight.
    std::optional<double> alpha {};
    //IterationFitness: how much a gathered swarm raises it.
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
 * @brief The settings with every value filled in. Plain numbers, so worker processes can read it
 * from shared memory.
 *
 * Parameters the method does not use are 0.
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
 * @brief Name, parameters and default values of a method.
 */
struct InertiaMethodInfo {
    struct Parameter {
        std::string name;
        double default_value;
    };
    InertiaMethod method;
    std::string name;
    std::vector<Parameter> parameters;
};

/**
 * @brief Every method with its parameters and defaults, in the order of InertiaMethod.
 *
 * The only place that holds them.
 */
const std::vector<InertiaMethodInfo>& get_inertia_methods();

/**
 * @brief Find a method by its name.
 *
 * @param name For example "linear".
 * @return The method.
 * @throws std::invalid_argument if there is no such method. The message lists all names.
 */
InertiaMethod find_inertia_method(const std::string& name);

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
InertiaParameters resolve_inertia(const InertiaSettings& settings);

/**
 * @brief The settings as text, for the banner and for printing. Has no effect on a run.
 *
 * @return 0.729 for a constant inertia weight, otherwise the method and its parameters:
 * linear(w_start=0.9, w_end=0.4).
 */
std::string describe_inertia(const InertiaSettings& settings);


/**
 * @brief How close two objective values are: the smaller magnitude divided by the larger one, in
 * [0, 1].
 *
 * For positive values this is min / max. Values of opposite sign give 0, and equal values give 1
 * (also 0 and 0). So the inertia weights calculated from it stay in their range for any objective,
 * not only for positive ones.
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
 * @brief The inertia weights of a run.
 *
 * Like the swarm (GBSwarmTopology), the numbers live in one block of memory_size doubles, which is
 * either owned or shared by several worker processes (pso_workers.hpp). The members below are views
 * into it. Only the ones the method needs have any elements.
 */
struct InertiaState {

    //A particle in the ranking.
    struct Ranked {
        double value;  //Its personal best value.
        std::uint64_t particle_idx;
    };

    InertiaParameters parameters;
    size_t nparticles;
    //Whether record_value has to be called: only if the method uses the particles' values.
    bool uses_values;
    //The numbers if this program owns them. Empty if they are in shared memory.
    std::vector<double> owned_memory;

    //All methods but the two below: one per iteration, for all particles. NaN for iteration 0 (burn
    //in), which uses none.
    std::span<double> inertia_per_iteration;

    //IterationFitness and Rank: every particle has its own inertia weight, common_inertia[0] +
    //particle_inertia[particle_idx]. A particle's own part is known as soon as it is evaluated, so
    //it is written in parallel. The common part needs the whole swarm, and is one number to set at
    //the end of the iteration.
    std::span<double> common_inertia;    //The part all particles have in common. 1 element.
    std::span<double> particle_inertia;  //The particle's own part. 1 element per particle.

    //IterationFitness: every particle's value in this iteration.
    std::span<double> values;
    std::span<Ranked> ranking;   //Rank: all particles, best first.
    std::span<Ranked> improved;  //Rank: work space for the ones that improved.

    /**
     * @brief Divide the memory into the parts the method needs. Calculates nothing, see initialize.
     *
     * @param shared_memory memory_size doubles shared by several processes, used as they are.
     * nullptr: own the memory.
     */
    InertiaState(
        const InertiaParameters& parameters_,
        size_t nparticles_,
        int iterations,
        double* shared_memory
    );

    //The views point into this object's own memory, so it must not be copied.
    InertiaState(const InertiaState&) = delete;
    InertiaState& operator=(const InertiaState&) = delete;

    /**
     * @brief Number of doubles a method needs, rounded up so that every part starts on a new cache
     * line.
     */
    static size_t memory_size(
        const InertiaParameters& parameters,
        size_t nparticles,
        int iterations
    );

    /**
     * @brief BEFORE THE RUN: calculate every inertia weight that is known in advance, and the start
     * values of the other methods.
     *
     * The random numbers are drawn here too. Only the finished inertia weights are stored, one per
     * iteration.
     *
     * @param seed The run's seed.
     */
    void initialize(unsigned long long seed);

    /**
     * @brief Inertia weight of a particle in an iteration. Not for iteration 0, which has no
     * velocity update.
     */
    double get_inertia_weight(size_t particle_idx, int iteration) const {
        if(particle_inertia.empty()){
            return inertia_per_iteration[static_cast<size_t>(iteration)];
        }
        return common_inertia[0] + particle_inertia[particle_idx];
    }

    /**
     * @brief PARALLEL PART: use the value of one particle. Call it before its personal best is
     * updated, if uses_values.
     *
     * Only touches this particle's data and the caller's own counter, so particles can be recorded
     * in any order.
     *
     * @param previous_best The particle's personal best value before this evaluation.
     * @param successes Counter of the calling thread or worker: its particles that improved their
     * personal best.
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
                //Evolution speed: 1 if the personal best did not change, smaller the more it
                //improved. The first best has nothing to be compared with, so it counts as no
                //change.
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
     * @brief SERIAL PART: calculate the inertia weights of the next iteration. Call it once every
     * value is recorded and the personal and global bests are updated.
     *
     * @param iteration The iteration that just ended.
     * @param pbest_val Personal best value of every particle.
     * @param gbest_val Global best value.
     * @param successes The counters of all threads or workers, added up.
     */
    void finish_iteration(
        int iteration,
        std::span<const double> pbest_val,
        double gbest_val,
        size_t successes
    );

    /**
     * @brief Inertia weight of every iteration, NaN for iteration 0.
     *
     * @return Empty if every particle has its own.
     */
    std::optional<std::vector<double>> collect_history() const {
        if(!particle_inertia.empty()){
            return std::nullopt;
        }
        return std::vector<double>(inertia_per_iteration.begin(), inertia_per_iteration.end());
    }
};
