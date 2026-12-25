/**
 * @file learning.cpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Learning methods (implementation): properties and parameters of the methods, and the
 * choice of exemplars for CLPSO.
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

//Properties of all methods, see LearningMethodInfo. Must be in the order of LearningMethod, because
//the enum value is used as the index.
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

//Connects the name of a parameter with its members in LearningSettings (given by the user) and
//LearningParameters (resolved), so that all parameters can be handled in one loop.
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
 * @brief Number of doubles that take up as much memory as count 4-byte integers.
 */
constexpr size_t count_doubles(size_t count){
    return (count + 1) / 2;
}


//RANDOM NUMBERS. All parts of a run share one random stream, each starting at its own position:
//      0            swarm and velocity updates (pso_detail::first_draw)
//      2^63         inertia weights (inertia.cpp)
//      2^63 + 2^62  learning method
//Here every (iteration, particle) pair has 3 * ndims + 2 consecutive numbers:
//      3 * d        whether to learn from another particle in dimension d
//      3 * d + 1    first candidate for dimension d
//      3 * d + 2    second candidate for dimension d
//      3 * ndims    dimension used if no dimension learns from another particle ...
//      3 * ndims + 1    ... and the particle to learn from in it
//Positions wrap around at 2^64. Extremely long runs therefore use some numbers twice, but stay
//reproducible.
constexpr std::uint64_t FIRST_LEARNING_DRAW {(std::uint64_t{1} << 63) + (std::uint64_t{1} << 62)};

/**
 * @brief Convert a uniform random number on [0, 1) to an index from 0 to count - 1.
 */
size_t scale_to_index(double uniform, size_t count){
    return static_cast<size_t>(uniform * static_cast<double>(count));
}

/**
 * @brief Choose a random particle other than particle_idx, all with the same probability.
 *
 * Draws a place in the list of the other nparticles - 1 particles. Places from particle_idx on
 * belong to the particle one index higher, because particle_idx is missing from the list.
 *
 * @param uniform Random number on [0, 1).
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
 * @brief Choose a random particle other than particle_idx and rival, all with the same probability.
 *
 * Works like pick_other, with two particles missing from the list. The lower index must be skipped
 * first.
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

    //Parameters that the method does not use are 0 and pass these checks. The upper limit keeps the
    //gap within the range of the 4-byte counter.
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

    //Place the arrays one after another in the block, in the same order as in memory_size.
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

    //Pc = pc_min + (pc_max - pc_min) (exp(10 i / (n - 1)) - 1) / (exp(10) - 1), with i = 0 for the
    //first particle. The paper counts particles from 1 and has i - 1 instead. The curve rises
    //slowly at first, so most particles rely on their own best and only the last ones learn much
    //from others. n - 1 is never 0: validate_and_build_bounds rejects swarms smaller than
    //min_particles.
    const double last {static_cast<double>(nparticles - 1)};
    for(size_t particle_idx = 0; particle_idx < nparticles; ++particle_idx){
        const double rise {
            (std::exp(10.0 * static_cast<double>(particle_idx) / last) - 1.0)
            / (std::exp(10.0) - 1.0)
        };
        learning_probability[particle_idx] =
            parameters.pc_min + (parameters.pc_max - parameters.pc_min) * rise;
    }

    //Every particle is its own exemplar until the first choice in iteration 1.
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

    //draw(k) is random number k of this particle in this iteration, see FIRST_LEARNING_DRAW.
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
            //Tournament: of two random other particles, take the one with the better personal best.
            //On a tie the second one wins.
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

    //Every particle must learn from at least one other particle. If none was chosen, use a random
    //other particle in one random dimension.
    if(!learns_from_others){
        const size_t d {scale_to_index(draw(3 * ndims), ndims)};
        const size_t other {pick_other(draw(3 * ndims + 1), nparticles, particle_idx)};
        own_exemplars[d] = static_cast<std::uint32_t>(other);
    }
}
