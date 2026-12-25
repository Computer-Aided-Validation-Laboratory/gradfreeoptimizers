/**
 * @file inertia.cpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Inertia weight methods (implementation): their parameters and formulas.
 *
 * @version 0.1
 * @date 2026-12-24
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "inertia.hpp"

#include <algorithm>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include "../pso_workers_constants.hpp"
#include "../wyrand.hpp"

using pso_workers::round_to_cache_line;

namespace {

//Names, parameters and defaults of all methods. Must be in the order of InertiaMethod, because the
//enum value is used as the index.
const std::vector<InertiaMethodInfo> METHODS {
    {InertiaMethod::Constant, "constant", {{"weight", 0.729}}},  //Clerc-Kennedy, ensures stability.
    {InertiaMethod::Linear, "linear", {{"w_start", 0.9}, {"w_end", 0.4}}},
    {InertiaMethod::Exponential1, "exponential_1", {{"w_start", 0.9}, {"w_end", 0.4}}},
    {InertiaMethod::Exponential2, "exponential_2", {{"w_start", 0.9}, {"w_end", 0.4}}},
    {InertiaMethod::ExponentialRegulated,
     "exponential_regulated",
     {{"w_max", 0.9}, {"w_min", 0.4}, {"d1", 0.15}, {"d2", 1.0}}},
    {InertiaMethod::Logarithmic, "logarithmic", {{"w_start", 0.9}, {"w_end", 0.4}}},
    {InertiaMethod::Oscillating,
     "oscillating",
     {{"w_max", 0.9}, {"w_min", 0.4}, {"k", 7.0}, {"oscillating_fraction", 0.75}}},
    {InertiaMethod::Random, "random", {}},
    {InertiaMethod::ChaoticLinear, "chaotic_linear", {{"w_start", 0.9}, {"w_end", 0.4}}},
    {InertiaMethod::ChaoticRandom, "chaotic_random", {}},
    {InertiaMethod::SuccessRate, "success_rate", {{"w_max", 1.0}, {"w_min", 0.0}}},
    {InertiaMethod::GlobalBest, "global_best", {{"offset", 1.1}}},
    {InertiaMethod::IterationFitness,
     "iteration_fitness",
     {{"w_initial", 0.65}, {"alpha", 0.3}, {"beta", 0.1}}},
    {InertiaMethod::Rank, "rank", {{"w_max", 0.9}, {"w_min", 0.4}}},
};

//Connects the name of a parameter with its members in InertiaSettings (given by the user) and
//InertiaParameters (resolved), so that all parameters can be handled in one loop.
struct ParameterField {
    std::string_view name;
    std::optional<double> InertiaSettings::* given;
    double InertiaParameters::* resolved;
};
constexpr ParameterField FIELDS[] {
    {"weight", &InertiaSettings::weight, &InertiaParameters::weight},
    {"w_start", &InertiaSettings::w_start, &InertiaParameters::w_start},
    {"w_end", &InertiaSettings::w_end, &InertiaParameters::w_end},
    {"w_min", &InertiaSettings::w_min, &InertiaParameters::w_min},
    {"w_max", &InertiaSettings::w_max, &InertiaParameters::w_max},
    {"d1", &InertiaSettings::d1, &InertiaParameters::d1},
    {"d2", &InertiaSettings::d2, &InertiaParameters::d2},
    {"k", &InertiaSettings::k, &InertiaParameters::k},
    {"oscillating_fraction",
     &InertiaSettings::oscillating_fraction,
     &InertiaParameters::oscillating_fraction},
    {"offset", &InertiaSettings::offset, &InertiaParameters::offset},
    {"w_initial", &InertiaSettings::w_initial, &InertiaParameters::w_initial},
    {"alpha", &InertiaSettings::alpha, &InertiaParameters::alpha},
    {"beta", &InertiaSettings::beta, &InertiaParameters::beta},
};

/**
 * @brief The entry of a method in METHODS.
 */
const InertiaMethodInfo& get_method_info(InertiaMethod method){
    return METHODS.at(static_cast<size_t>(method));
}

/**
 * @brief Look up a parameter of a method by its name.
 *
 * @return nullptr if the method does not use this parameter.
 */
const InertiaMethodInfo::Parameter* find_parameter(
    const InertiaMethodInfo& info,
    std::string_view name
){
    for(const auto& parameter : info.parameters){
        if(parameter.name == name){
            return &parameter;
        }
    }
    return nullptr;
}

/**
 * @brief Whether the method has a separate inertia weight for each particle.
 */
bool has_particle_inertia(InertiaMethod method){
    return method == InertiaMethod::IterationFitness || method == InertiaMethod::Rank;
}


//RANDOM NUMBERS. Inertia weights use the run's random stream from position 2^63 on, two numbers per
//iteration. The other parts of a run use different positions (see learning.cpp for an overview), so
//the initial swarm and the r1 and r2 of the velocity update are the same for every inertia method.
constexpr std::uint64_t FIRST_INERTIA_DRAW {std::uint64_t{1} << 63};

/**
 * @brief Uniform random number on [0, 1) of an iteration. Used by Random and ChaoticRandom.
 */
double draw_uniform(std::uint64_t start, size_t iteration){
    return wyrand::draw_unit(start, FIRST_INERTIA_DRAW + 2 * iteration);
}

/**
 * @brief Random number on [0, 1) that starts the chaotic sequence, or restarts it at the given
 * iteration.
 */
double draw_chaos_start(std::uint64_t start, size_t iteration){
    return wyrand::draw_unit(start, FIRST_INERTIA_DRAW + 2 * iteration + 1);
}

/**
 * @brief Next number of a chaotic sequence on [0, 1]: the logistic map z -> 4 z (1 - z).
 *
 * The values 0, 0.25, 0.5, 0.75 and 1 lead to a constant sequence, and rounding can produce them in
 * long runs. The sequence then restarts from a new random number.
 */
double advance_chaos(
    double z,
    std::uint64_t start,
    size_t iteration
){
    if(z == 0.0 || z == 0.25 || z == 0.5 || z == 0.75 || z == 1.0){
        z = draw_chaos_start(start, iteration);
    }
    return 4.0 * z * (1.0 - z);
}


/**
 * @brief Mean of the finite values, or empty if there are none.
 */
std::optional<double> calc_finite_mean(std::span<const double> values){
    double sum {0.0};
    size_t count {0};
    for(const double value : values){
        if(!std::isfinite(value)){
            continue;
        }
        sum += value;
        ++count;
    }
    if(count == 0){
        return std::nullopt;
    }
    return sum / static_cast<double>(count);
}

} //namespace


const std::vector<InertiaMethodInfo>& get_inertia_methods(){
    return METHODS;
}


InertiaMethod find_inertia_method(const std::string& name){
    std::string names;
    for(const auto& info : METHODS){
        if(info.name == name){
            return info.method;
        }
        names += (names.empty() ? "" : ", ") + info.name;
    }
    throw std::invalid_argument("Unknown inertia method '" + name + "'. The methods are: " + names);
}


InertiaParameters resolve_inertia(const InertiaSettings& settings){
    const InertiaMethodInfo& info {get_method_info(settings.method)};

    InertiaParameters parameters;
    parameters.method = settings.method;
    for(const auto& field : FIELDS){
        const std::optional<double>& given {settings.*field.given};
        const auto* parameter {find_parameter(info, field.name)};
        if(!parameter){
            if(!given){
                continue;
            }
            std::string names;
            for(const auto& used : info.parameters){
                names += (names.empty() ? "" : ", ") + used.name;
            }
            throw std::invalid_argument(
                "Inertia method '" + info.name + "' takes "
                + (names.empty() ? "no parameters" : names) + ", got " + std::string(field.name)
            );
        }
        const double value {given.value_or(parameter->default_value)};
        if(!std::isfinite(value)){
            throw std::invalid_argument(
                "Inertia: " + parameter->name + " must be a finite number!"
            );
        }
        parameters.*field.resolved = value;
    }

    //Parameters that the method does not use are 0 and pass these checks.
    if(parameters.w_min > parameters.w_max){
        throw std::invalid_argument("Inertia: w_min must not be larger than w_max!");
    }
    if(parameters.k < 0.0 || parameters.k != std::floor(parameters.k)){
        throw std::invalid_argument("Inertia: k must be a whole number >= 0!");
    }
    if(parameters.method == InertiaMethod::Oscillating
       && !(parameters.oscillating_fraction > 0.0 && parameters.oscillating_fraction <= 1.0)){
        throw std::invalid_argument(
            "Inertia: oscillating_fraction must be larger than 0 and at most 1!"
        );
    }
    return parameters;
}


std::string describe_inertia(const InertiaSettings& settings){
    const InertiaMethodInfo& info {get_method_info(settings.method)};
    std::ostringstream out;
    if(settings.method == InertiaMethod::Constant){
        out << settings.weight.value_or(info.parameters.front().default_value);
        return out.str();
    }
    out << info.name << "(";
    bool is_first {true};
    for(const auto& parameter : info.parameters){
        const auto* field {std::find_if(std::begin(FIELDS), std::end(FIELDS), [&](const auto& f){
            return f.name == parameter.name;
        })};
        out << (is_first ? "" : ", ") << parameter.name << "="
            << (settings.*field->given).value_or(parameter.default_value);
        is_first = false;
    }
    out << ")";
    return out.str();
}


size_t InertiaState::memory_size(
    const InertiaParameters& parameters,
    size_t nparticles,
    int iterations
){
    if(!has_particle_inertia(parameters.method)){
        return round_to_cache_line(static_cast<size_t>(std::max(iterations, 0)));
    }
    //common_inertia and particle_inertia.
    const size_t common {round_to_cache_line(1) + round_to_cache_line(nparticles)};
    if(parameters.method == InertiaMethod::IterationFitness){
        return common + round_to_cache_line(nparticles);
    }
    //Rank: ranking and improved.
    return common + 2 * nparticles * (sizeof(Ranked) / sizeof(double));
}


InertiaState::InertiaState(
    const InertiaParameters& parameters_,
    size_t nparticles_,
    int iterations,
    double* shared_memory
)
    : parameters(parameters_),
      nparticles(nparticles_),
      uses_values(
          parameters_.method == InertiaMethod::SuccessRate
          || parameters_.method == InertiaMethod::IterationFitness
      ),
      owned_memory(shared_memory ? 0 : memory_size(parameters_, nparticles_, iterations)){

    //Place the arrays one after another in the block, in the same order as in memory_size.
    double* memory {shared_memory ? shared_memory : owned_memory.data()};
    if(!has_particle_inertia(parameters.method)){
        inertia_per_iteration = {memory, static_cast<size_t>(std::max(iterations, 0))};
        return;
    }

    common_inertia = {memory, 1};
    memory += round_to_cache_line(1);
    particle_inertia = {memory, nparticles};
    memory += round_to_cache_line(nparticles);
    if(parameters.method == InertiaMethod::IterationFitness){
        values = {memory, nparticles};
    }
    else{
        static_assert(sizeof(Ranked) % sizeof(double) == 0 && alignof(Ranked) <= alignof(double));
        Ranked* first {reinterpret_cast<Ranked*>(memory)};
        ranking = {first, nparticles};
        improved = {first + nparticles, nparticles};
    }
}


void InertiaState::initialize(unsigned long long seed){

    //NaN marks iterations without a weight. It stays for iteration 0, which has no velocity update.
    std::fill(
        inertia_per_iteration.begin(),
        inertia_per_iteration.end(),
        std::numeric_limits<double>::quiet_NaN()
    );

    const size_t iterations {inertia_per_iteration.size()};
    const double total {static_cast<double>(iterations)};
    const std::uint64_t start {wyrand::stream_start(seed)};
    const InertiaParameters& p {parameters};

    //Set the weight of every iteration t = 1, 2, ... to calc_inertia(t). The order matters for the
    //chaotic methods, where each number depends on the one before.
    auto fill_inertia = [this, iterations](auto&& calc_inertia){
        for(size_t iteration = 1; iteration < iterations; ++iteration){
            inertia_per_iteration[iteration] = calc_inertia(iteration);
        }
    };

    switch(p.method){
        case InertiaMethod::Constant:
            fill_inertia([&](size_t){
                return p.weight;
            });
            break;

        case InertiaMethod::Linear:
            fill_inertia([&](size_t t){
                return p.w_start - (p.w_start - p.w_end) * static_cast<double>(t) / total;
            });
            break;

        case InertiaMethod::Exponential1:
            fill_inertia([&](size_t t){
                return p.w_end
                    + (p.w_start - p.w_end) * std::exp(-static_cast<double>(t) / (total / 10.0));
            });
            break;

        case InertiaMethod::Exponential2:
            fill_inertia([&](size_t t){
                const double scaled {static_cast<double>(t) / (total / 4.0)};
                return p.w_end + (p.w_start - p.w_end) * std::exp(-(scaled * scaled));
            });
            break;

        case InertiaMethod::ExponentialRegulated:
            fill_inertia([&](size_t t){
                return (p.w_max - p.w_min - p.d1)
                    * std::exp(1.0 / (1.0 + p.d2 * static_cast<double>(t) / total));
            });
            break;

        case InertiaMethod::Logarithmic:
            fill_inertia([&](size_t t){
                return p.w_start
                    + (p.w_end - p.w_start)
                    * std::log10(1.0 + 9.0 * static_cast<double>(t) / total);
            });
            break;

        case InertiaMethod::Oscillating: {
            //The period is chosen so that the oscillations end exactly at a minimum, where the
            //weight then stays.
            const double oscillating_iterations {p.oscillating_fraction * total};
            const double period {2.0 * oscillating_iterations / (3.0 + 2.0 * p.k)};
            fill_inertia([&](size_t t){
                const double time {static_cast<double>(t)};
                if(time >= oscillating_iterations){
                    return p.w_min;
                }
                return (p.w_min + p.w_max) / 2.0
                    + (p.w_max - p.w_min) / 2.0 * std::cos(2.0 * std::numbers::pi * time / period);
            });
            break;
        }

        case InertiaMethod::Random:
            fill_inertia([&](size_t t){
                return 0.5 + draw_uniform(start, t) / 2.0;
            });
            break;

        case InertiaMethod::ChaoticLinear: {
            double z {draw_chaos_start(start, 0)};
            fill_inertia([&](size_t t){
                z = advance_chaos(z, start, t);
                return (p.w_start - p.w_end) * static_cast<double>(iterations - t) / total
                    + p.w_end * z;
            });
            break;
        }

        case InertiaMethod::ChaoticRandom: {
            double z {draw_chaos_start(start, 0)};
            fill_inertia([&](size_t t){
                z = advance_chaos(z, start, t);
                return 0.5 * draw_uniform(start, t) + 0.5 * z;
            });
            break;
        }

        //Calculated in finish_iteration.
        case InertiaMethod::SuccessRate:
        case InertiaMethod::GlobalBest:
        case InertiaMethod::IterationFitness:
            break;

        case InertiaMethod::Rank:
            //The particles have no values yet, so the first ranking is by index.
            common_inertia[0] = p.w_min;
            for(size_t place = 0; place < nparticles; ++place){
                ranking[place] = {std::numeric_limits<double>::infinity(), place};
                particle_inertia[place] = (p.w_max - p.w_min) * static_cast<double>(place + 1)
                    / static_cast<double>(nparticles);
            }
            break;
    }
}


void InertiaState::finish_iteration(
    int iteration,
    std::span<const double> pbest_val,
    double gbest_val,
    size_t successes
){
    const InertiaParameters& p {parameters};
    const size_t next {static_cast<size_t>(iteration) + 1};

    switch(p.method){
        case InertiaMethod::SuccessRate:
            //After the last iteration there is no next one.
            if(next >= inertia_per_iteration.size()){
                break;
            }
            inertia_per_iteration[next] = p.w_min
                + (p.w_max - p.w_min)
                    * (static_cast<double>(successes) / static_cast<double>(nparticles));
            break;

        case InertiaMethod::GlobalBest: {
            if(next >= inertia_per_iteration.size()){
                break;
            }
            //If no personal best is finite yet, use the largest weight to keep exploring.
            const std::optional<double> mean {calc_finite_mean(pbest_val)};
            inertia_per_iteration[next] =
                p.offset - (mean ? calc_bounded_ratio(gbest_val, *mean) : 0.0);
            break;
        }

        case InertiaMethod::IterationFitness: {
            //Aggregation degree: similarity of the best and the mean value of this iteration. Close
            //to 1 once the swarm has contracted.
            const std::optional<double> mean {calc_finite_mean(values)};
            double aggregation {0.0};
            if(mean){
                double best {std::numeric_limits<double>::infinity()};
                for(const double value : values){
                    if(std::isfinite(value) && value < best){
                        best = value;
                    }
                }
                aggregation = calc_bounded_ratio(best, *mean);
            }
            common_inertia[0] = p.w_initial + p.beta * aggregation;
            break;
        }

        case InertiaMethod::Rank: {
            //Sort by value, and by index for equal values, so that the ranking is always unique.
            auto is_better = [](const Ranked& a, const Ranked& b){
                return a.value < b.value || (a.value == b.value && a.particle_idx < b.particle_idx);
            };

            //Usually only a few particles improve, and the others are still in order. Sorting only
            //the improved ones and merging them back in is faster than sorting everything.

            //1. Split the ranking: kept particles move to the front, improved ones to improved.
            size_t n_kept {0};
            size_t n_improved {0};
            for(const Ranked entry : ranking){
                const double value {pbest_val[entry.particle_idx]};
                if(value < entry.value){
                    improved[n_improved++] = {value, entry.particle_idx};
                }
                else{
                    ranking[n_kept++] = entry;
                }
            }
            if(n_improved == 0){
                break;
            }
            //2. Sort the improved particles.
            std::sort(
                improved.begin(),
                improved.begin() + static_cast<std::ptrdiff_t>(n_improved),
                is_better
            );

            //3. Merge both lists, filling the ranking from the last place to the first. This way no
            //   kept particle is overwritten before it has been moved.
            for(size_t place = nparticles; n_improved > 0; --place){
                const bool is_kept_worse {
                    n_kept > 0 && is_better(improved[n_improved - 1], ranking[n_kept - 1])
                };
                ranking[place - 1] = is_kept_worse ? ranking[--n_kept] : improved[--n_improved];
            }

            //4. The weight grows with the rank: the best particle gets the smallest one.
            for(size_t place = 0; place < nparticles; ++place){
                particle_inertia[ranking[place].particle_idx] = (p.w_max - p.w_min)
                    * static_cast<double>(place + 1) / static_cast<double>(nparticles);
            }
            break;
        }

        //Known before the run.
        default:
            break;
    }
}
