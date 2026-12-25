/**
 * @file learning.cpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Learning method of the particle swarm optimizer (implementation): the table of methods and
 * the exemplars of CLPSO.
 *
 * @version 0.1
 * @date 2026-12-25
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "learning.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include "../pso_workers_constants.hpp"
#include "../wyrand.hpp"

using pso_workers::round_to_cache_line;

namespace {

//THE METHODS, in the order of LearningMethod. What the entries mean: LearningMethodInfo.
const std::vector<LearningMethodInfo> METHODS {
    {.method = LearningMethod::Standard,
     .name = "standard",
     .parameters = {},
     .min_particles = 1,
     .has_social_pull = true,
     .uses_exemplars = false,
     .reads_other_bests = false},
    {.method = LearningMethod::Comprehensive,
     .name = "comprehensive",
     .parameters = {{"refreshing_gap", 7.0}, {"pc_min", 0.05}, {"pc_max", 0.5}},
     .min_particles = 3,
     .has_social_pull = false,
     .uses_exemplars = true,
     .reads_other_bests = true},
};

//Where each parameter is stored, in the user's settings and in the resolved ones.
struct ParameterField {
    std::string_view name;
    std::optional<double> LearningSettings::* given;
    double LearningParameters::* resolved;
};
constexpr ParameterField FIELDS[] {
    {"refreshing_gap", &LearningSettings::refreshing_gap, &LearningParameters::refreshing_gap},
    {"pc_min", &LearningSettings::pc_min, &LearningParameters::pc_min},
    {"pc_max", &LearningSettings::pc_max, &LearningParameters::pc_max},
};

/**
 * @brief Number of doubles that hold count 4-byte numbers.
 */
constexpr size_t count_doubles(size_t count){
    return (count + 1) / 2;
}


//RANDOM NUMBERS. The swarm uses the run's stream from position 0 (pso_detail::first_draw), the
//inertia weight from 2^63, and the learning method from 2^63 + 2^62. Every (iteration, particle)
//has its own cell of 3 ndims + 2 numbers there:
//      3 d         learn from another particle in dimension d?
//      3 d + 1, 2  the two candidates of the tournament
//      3 ndims     the dimension, and
//      3 ndims + 1 the particle to follow in it, if no dimension learns from another particle.
//Numbers that are not needed are never calculated. In extremely long runs the positions reach the
//end of the stream and go on from its start. That uses numbers twice, but the run stays
//reproducible.
constexpr std::uint64_t FIRST_LEARNING_DRAW {(std::uint64_t{1} << 63) + (std::uint64_t{1} << 62)};

/**
 * @brief Turn a uniform random number on [0, 1) into a whole number from 0 to count - 1.
 */
size_t scale_to_index(double uniform, size_t count){
    return static_cast<size_t>(uniform * static_cast<double>(count));
}

/**
 * @brief A random particle other than particle_idx.
 *
 * Picks one of the n - 1 others by its place in the list without particle_idx. No number is ever
 * rejected and drawn again, so every choice needs exactly one.
 */
size_t pick_other(
    double uniform,
    size_t nparticles,
    size_t particle_idx
){
    size_t place {scale_to_index(uniform, nparticles - 1)};
    if(place >= particle_idx){
        ++place;
    }
    return place;
}

/**
 * @brief A random particle other than particle_idx and rival. The same idea with two particles
 * missing from the list.
 */
size_t pick_third(
    double uniform,
    size_t nparticles,
    size_t particle_idx,
    size_t rival
){
    size_t place {scale_to_index(uniform, nparticles - 2)};
    if(place >= std::min(particle_idx, rival)){
        ++place;
    }
    if(place >= std::max(particle_idx, rival)){
        ++place;
    }
    return place;
}

} //namespace


const std::vector<LearningMethodInfo>& get_learning_methods(){
    return METHODS;
}

const LearningMethodInfo& get_learning_info(LearningMethod method){
    return METHODS.at(static_cast<size_t>(method));
}


LearningMethod find_learning_method(const std::string& name){
    std::string names;
    for(const auto& info : METHODS){
        if(info.name == name){
            return info.method;
        }
        names += (names.empty() ? "" : ", ") + info.name;
    }
    throw std::invalid_argument(
        "Unknown learning method '" + name + "'. The methods are: " + names
    );
}


LearningParameters resolve_learning(const LearningSettings& settings){
    const LearningMethodInfo& info {get_learning_info(settings.method)};

    LearningParameters parameters;
    parameters.method = settings.method;
    for(const auto& field : FIELDS){
        const std::optional<double>& given {settings.*field.given};
        const auto parameter {
            std::find_if(info.parameters.begin(), info.parameters.end(), [&](const auto& p){
                return p.name == field.name;
            })
        };
        if(parameter == info.parameters.end()){
            if(!given){
                continue;
            }
            throw std::invalid_argument(
                "Learning method '" + info.name + "' does not use " + std::string(field.name) + "!"
            );
        }
        const double value {given.value_or(parameter->default_value)};
        if(!std::isfinite(value)){
            throw std::invalid_argument(
                "Learning: " + parameter->name + " must be a finite number!"
            );
        }
        parameters.*field.resolved = value;
    }

    //Methods without these parameters have 0 here, which passes. The gap has to fit into the 4-byte
    //counter.
    if(parameters.refreshing_gap < 0.0
       || parameters.refreshing_gap != std::floor(parameters.refreshing_gap)
       || parameters.refreshing_gap > 1e9){
        throw std::invalid_argument(
            "Learning: refreshing_gap must be a whole number from 0 to 1e9!"
        );
    }
    if(!(parameters.pc_min >= 0.0 && parameters.pc_min <= parameters.pc_max
         && parameters.pc_max <= 1.0)){
        throw std::invalid_argument(
            "Learning: pc_min and pc_max must be probabilities with 0 <= pc_min <= pc_max <= 1!"
        );
    }
    return parameters;
}


std::string describe_learning(const LearningSettings& settings){
    const LearningMethodInfo& info {get_learning_info(settings.method)};
    std::ostringstream out;
    out << info.name;
    for(size_t k = 0; k < info.parameters.size(); ++k){
        const auto& parameter {info.parameters[k]};
        const auto* field {std::find_if(std::begin(FIELDS), std::end(FIELDS), [&](const auto& f){
            return f.name == parameter.name;
        })};
        out << (k == 0 ? "(" : ", ") << parameter.name << "="
            << (settings.*field->given).value_or(parameter.default_value);
    }
    if(!info.parameters.empty()){
        out << ")";
    }
    return out.str();
}


size_t LearningState::memory_size(
    const LearningParameters& parameters,
    size_t nparticles,
    size_t ndims
){
    if(!get_learning_info(parameters.method).uses_exemplars){
        return 0;
    }
    return round_to_cache_line(nparticles)                         //learning_probability
        + round_to_cache_line(count_doubles(nparticles))           //stuck_iterations
        + round_to_cache_line(count_doubles(nparticles * ndims));  //exemplars
}


LearningState::LearningState(
    const LearningParameters& parameters_,
    size_t nparticles_,
    size_t ndims_,
    double* shared_memory
)
    : parameters(parameters_),
      nparticles(nparticles_),
      ndims(ndims_),
      reads_other_bests(get_learning_info(parameters_.method).reads_other_bests),
      owned_memory(shared_memory ? 0 : memory_size(parameters_, nparticles_, ndims_)){

    if(!get_learning_info(parameters.method).uses_exemplars){
        return;
    }

    double* memory {shared_memory ? shared_memory : owned_memory.data()};
    learning_probability = {memory, nparticles};
    memory += round_to_cache_line(nparticles);
    stuck_iterations = {reinterpret_cast<std::uint32_t*>(memory), nparticles};
    memory += round_to_cache_line(count_doubles(nparticles));
    exemplars = {reinterpret_cast<std::uint32_t*>(memory), nparticles * ndims};
}


void LearningState::initialize(){
    if(learning_probability.empty()){
        return;
    }

    //Pc rises from pc_min for the first particle to pc_max for the last, slowly at first. So most
    //particles rely on their own best, and a few learn a lot from others. The paper counts
    //particles from 1 and has i - 1 here, particle_idx starts at 0. nparticles - 1 is never 0: a
    //swarm smaller than min_particles is rejected before the run (validate_and_build_bounds).
    const double last {static_cast<double>(nparticles - 1)};
    for(size_t particle_idx = 0; particle_idx < nparticles; ++particle_idx){
        const double rise {
            (std::exp(10.0 * static_cast<double>(particle_idx) / last) - 1.0)
            / (std::exp(10.0) - 1.0)
        };
        learning_probability[particle_idx] =
            parameters.pc_min + (parameters.pc_max - parameters.pc_min) * rise;
    }

    //Until iteration 1 everybody follows itself.
    std::fill(stuck_iterations.begin(), stuck_iterations.end(), 0u);
    for(size_t index = 0; index < exemplars.size(); ++index){
        exemplars[index] = static_cast<std::uint32_t>(index / ndims);
    }
}


void LearningState::choose_exemplars(
    size_t particle_idx,
    int iteration,
    std::span<const double> pbest_val,
    std::uint64_t stream_start
){

    //This particle's random numbers in this iteration: draw(0) ... draw(3 ndims + 1).
    const std::uint64_t numbers_per_cell {3 * static_cast<std::uint64_t>(ndims) + 2};
    const std::uint64_t cell {
        wyrand::calc_cell(static_cast<std::uint64_t>(iteration), particle_idx)
    };
    const std::uint64_t first {FIRST_LEARNING_DRAW + numbers_per_cell * cell};
    auto draw = [&](std::uint64_t place){
        return wyrand::draw_unit(stream_start, first + place);
    };

    const std::span<std::uint32_t> own_exemplars {exemplars.subspan(particle_idx * ndims, ndims)};
    const double probability {learning_probability[particle_idx]};
    bool learns_from_others {false};

    for(size_t d = 0; d < ndims; ++d){
        size_t exemplar {particle_idx};
        if(draw(3 * d) < probability){
            //Tournament: two different other particles, the one with the better personal best wins.
            //The second one on a tie.
            const double uniform1 {draw(3 * d + 1)};
            const double uniform2 {draw(3 * d + 2)};
            const size_t candidate1 {pick_other(uniform1, nparticles, particle_idx)};
            const size_t candidate2 {pick_third(uniform2, nparticles, particle_idx, candidate1)};
            if(pbest_val[candidate1] < pbest_val[candidate2]){
                exemplar = candidate1;
            }
            else{
                exemplar = candidate2;
            }
            learns_from_others = true;
        }
        own_exemplars[d] = static_cast<std::uint32_t>(exemplar);
    }

    //Everybody has to learn something from somebody else: one random dimension follows one random
    //other particle.
    if(!learns_from_others){
        const size_t d {scale_to_index(draw(3 * ndims), ndims)};
        const size_t other {pick_other(draw(3 * ndims + 1), nparticles, particle_idx)};
        own_exemplars[d] = static_cast<std::uint32_t>(other);
    }
}
