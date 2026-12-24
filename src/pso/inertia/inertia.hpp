/**
 * @file inertia.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Inertia weight of the particle swarm optimizer (header): every way to set w in v = w v + ...
 *
 * The methods, their formulas and when to use them: README.md in this folder. There are two kinds:
 *
 *  1. Known before the run (constant, linear, ..., chaotic_random). InertiaState::initialize calculates the weight of every
 *     iteration, random numbers included. The loop only reads them.
 *  2. Depends on the swarm (success_rate, global_best, iteration_fitness, rank). The weights of the next iteration are
 *     calculated from this one, in two parts:
 *       record_value     : parallel, for every evaluated particle, by whoever evaluated it.
 *       finish_iteration : serial, once per iteration, after the global best.
 *
 * Every method computes and stores only what it needs: each of these functions has a switch on the method.
 *
 * The weights are the same on any number of threads and worker processes, bit for bit. Whole numbers may be added up in any
 * order, so successes are counted per thread or worker. Sums of doubles depend on the order, so they are always done
 * serially, in the order of the particles.
 *
 * Adding a method: a value in InertiaMethod, a row in METHODS and a case in the switches it needs (inertia.cpp), its name in
 * gfo/inertia_settings.py, and its formula in tests/test_pso_inertia.py and the README.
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
    //Depends on the swarm: one weight for all particles.
    SuccessRate,
    GlobalBest,
    //Depends on the swarm: every particle has its own weight.
    IterationFitness,
    Rank,
};


/**
 * @brief The inertia settings of a run, as the user gives them.
 *
 * A parameter that is left empty gets the method's default. Setting one the method does not use is an error, see
 * resolve_inertia.
 *      settings.inertia = 0.7;                                 //Constant.
 *      settings.inertia = InertiaMethod::Linear;               //All defaults.
 *      settings.inertia.w_start = 0.8;
 */
struct InertiaSettings {
    InertiaMethod method {InertiaMethod::Constant};

    std::optional<double> weight {};                //Constant: the weight.
    std::optional<double> w_start {};               //Weight at the start of the run ...
    std::optional<double> w_end {};                 //... and at its end. w_start < w_end gives an increasing weight.
    std::optional<double> w_min {};                 //Smallest ...
    std::optional<double> w_max {};                 //... and largest weight.
    std::optional<double> d1 {};                    //ExponentialRegulated: lowers the whole curve.
    std::optional<double> d2 {};                    //ExponentialRegulated: how fast it falls.
    std::optional<double> k {};                     //Oscillating: number of waves, a whole number. The run has k + 1.5 of them.
    std::optional<double> oscillating_fraction {};  //Oscillating: part of the run that oscillates. After it the weight is w_min.
    std::optional<double> offset {};                //GlobalBest: the largest weight.
    std::optional<double> w_initial {};             //IterationFitness: weight without any correction.
    std::optional<double> alpha {};                 //IterationFitness: how much a fast improvement lowers the weight.
    std::optional<double> beta {};                  //IterationFitness: how much a gathered swarm raises it.

    InertiaSettings() = default;
    InertiaSettings(double constant_weight) : weight(constant_weight) {}
    InertiaSettings(InertiaMethod method_) : method(method_) {}
};


/**
 * @brief The settings with every value filled in. Plain numbers, so worker processes can read it from shared memory.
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

//Every method, in the order of InertiaMethod. The only place that holds their names, parameters and defaults.
const std::vector<InertiaMethodInfo>& get_inertia_methods();

//The method with this name. Throws std::invalid_argument, naming every method, if there is none.
InertiaMethod find_inertia_method(const std::string& name);

//Check the settings and fill in the defaults. Throws std::invalid_argument.
InertiaParameters resolve_inertia(const InertiaSettings& settings);

//The settings as text: 0.729 for a constant weight, otherwise e.g. linear(w_start=0.9, w_end=0.4).
std::string describe_inertia(const InertiaSettings& settings);


/**
 * @brief How close two objective values are: the smaller magnitude divided by the larger one, in [0, 1].
 *
 * For positive values this is min / max. Values of opposite sign give 0, and equal values give 1 (also 0 and 0). So the
 * weights calculated from it stay in their range for any objective, not only for positive ones.
 */
inline double calc_bounded_ratio(double a, double b){
    if(a == b) return 1.0;
    if((a < 0.0) != (b < 0.0)) return 0.0;
    const double size_a {std::abs(a)};
    const double size_b {std::abs(b)};
    return size_a < size_b ? size_a / size_b : size_b / size_a;
}


/**
 * @brief The inertia weights of a run.
 *
 * Like the swarm (GBSwarmTopology), the numbers live in one block of memory_size doubles, which is either owned or shared by
 * several worker processes (pso_workers.hpp). The members below are views into it. Only the ones the method needs have any
 * elements.
 */
struct InertiaState {

    //A particle in the ranking.
    struct Ranked {
        double value;               //Its personal best value.
        std::uint64_t particle_idx;
    };

    InertiaParameters parameters;
    size_t nparticles;
    bool uses_values;                   //Whether record_value has to be called: only if the method uses the particles' values.
    std::vector<double> owned_memory;   //The numbers if this program owns them. Empty if they are in shared memory.

    std::span<double> weights;          //All methods but the two below: weight of every iteration. 0 (the burn in) uses none: NaN.

    //IterationFitness and Rank: weight of a particle = swarm_part[0] + particle_part[particle_idx].
    std::span<double> swarm_part;       //1 element.
    std::span<double> particle_part;    //1 element per particle.

    std::span<double> values;           //IterationFitness: every particle's value in this iteration.
    std::span<Ranked> ranking;          //Rank: all particles, best first.
    std::span<Ranked> improved;         //Rank: work space for the ones that improved.

    //shared_memory: memory_size doubles that hold this run's weights, used as they are. nullptr: own the memory.
    InertiaState(const InertiaParameters& parameters_, size_t nparticles_, int iterations, double* shared_memory);

    //The views point into this object's own memory, so it must not be copied.
    InertiaState(const InertiaState&) = delete;
    InertiaState& operator=(const InertiaState&) = delete;

    //Number of doubles this method needs.
    static size_t memory_size(const InertiaParameters& parameters, size_t nparticles, int iterations);

    //Before the run: calculate the weights that are known in advance, and set the start values of the other methods.
    void initialize(unsigned long long seed);

    //Weight of a particle in an iteration (not iteration 0, which has no velocity update).
    double get_weight(size_t particle_idx, int iteration) const {
        if(particle_part.empty()) return weights[static_cast<size_t>(iteration)];
        return swarm_part[0] + particle_part[particle_idx];
    }

    /**
     * @brief PARALLEL PART: use the value of one particle. Call it before its personal best is updated, if uses_values.
     *
     * Only touches this particle's data and the caller's own counter, so particles can be recorded in any order.
     *
     * @param previous_best The particle's personal best value before this evaluation.
     * @param successes Counter of the calling thread or worker: its particles that improved their personal best.
     */
    void record_value(size_t particle_idx, double f_val, double previous_best, size_t& successes){
        switch(parameters.method){
            case InertiaMethod::SuccessRate:
                if(f_val < previous_best) ++successes;
                break;
            case InertiaMethod::IterationFitness: {
                values[particle_idx] = f_val;
                //Evolution speed: 1 if the personal best did not change, smaller the more it improved. The first best has
                //nothing to be compared with, so it counts as no change.
                const double best {f_val < previous_best ? f_val : previous_best};
                const double speed {std::isfinite(previous_best) ? calc_bounded_ratio(best, previous_best) : 1.0};
                particle_part[particle_idx] = -parameters.alpha * (1.0 - speed);
                break;
            }
            default: break;
        }
    }

    /**
     * @brief SERIAL PART: calculate the weights of the next iteration. Call it once every value is recorded and the personal and
     * global bests are updated.
     *
     * @param successes The counters of all threads or workers, added up.
     */
    void finish_iteration(int iteration, std::span<const double> pbest_val, double gbest_val, size_t successes);

    //Weight of every iteration, or empty if every particle has its own.
    std::optional<std::vector<double>> collect_history() const {
        if(!particle_part.empty()) return std::nullopt;
        return std::vector<double>(weights.begin(), weights.end());
    }
};
