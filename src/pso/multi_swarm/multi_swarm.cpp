/**
 * @file multi_swarm.cpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Multi-swarm methods (implementation): properties and parameters of the methods, splitting
 * of the dimensions, and the context.
 *
 * @version 0.1
 * @date 2027-01-02
 *
 * @copyright Copyright (c) 2027
 *
 */

#include "multi_swarm.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "../pso_workers_constants.hpp"
#include "../wyrand.hpp"

using pso_workers::round_to_cache_line;

namespace {

//Default of n_swarms in the table. The real one depends on the number of dimensions.
constexpr double DEPENDS_ON_NDIMS {0.0};

//A parameter that always has an effect, see NeededSwitch.
const NeededSwitch ALWAYS {};

//The parameters of both cooperative methods.
const std::vector<MethodParameter> COOPERATIVE_PARAMETERS {
    {"n_swarms", DEPENDS_ON_NDIMS},
    {"parallel_swarms", 0.0, ALWAYS, true},
};

//Properties of all methods, see MultiSwarmMethodInfo. Must be in the order of MultiSwarmMethod,
//because the enum value is used as the index.
//CooperativeHybrid needs 4 particles: one of the first half is overwritten, but not the best one.
const std::vector<MultiSwarmMethodInfo> METHODS {
    {.method = MultiSwarmMethod::Single,
     .name = "single",
     .parameters = {},
     .min_particles = 1,
     .has_parts = false,
     .has_full_swarm = true},
    {.method = MultiSwarmMethod::Cooperative,
     .name = "cooperative",
     .parameters = COOPERATIVE_PARAMETERS,
     .min_particles = 1,
     .has_parts = true,
     .has_full_swarm = false},
    {.method = MultiSwarmMethod::CooperativeHybrid,
     .name = "cooperative_hybrid",
     .parameters = COOPERATIVE_PARAMETERS,
     .min_particles = 4,
     .has_parts = true,
     .has_full_swarm = true},
};

//All parameters, see ParameterField.
const std::vector<ParameterField<MultiSwarmSettings, MultiSwarmParameters>> FIELDS {
    {"n_swarms", &MultiSwarmSettings::n_swarms, &MultiSwarmParameters::n_swarms},
    {
        "parallel_swarms",
        &MultiSwarmSettings::parallel_swarms,
        &MultiSwarmParameters::parallel_swarms
    },
};

//RANDOM NUMBERS. The exchange uses the run's random stream from here on, one number per iteration
//and swarm. The inertia weights before it (from 2^63 on) need two per iteration. learning.cpp has
//an overview of all parts.
constexpr std::uint64_t FIRST_EXCHANGE_DRAW {(std::uint64_t{1} << 63) + (std::uint64_t{1} << 61)};

} //namespace


const std::vector<MultiSwarmMethodInfo>& get_multi_swarm_methods(){
    return METHODS;
}

const MultiSwarmMethodInfo& get_multi_swarm_info(MultiSwarmMethod method){
    return METHODS.at(static_cast<size_t>(method));
}

const std::vector<ParameterField<MultiSwarmSettings, MultiSwarmParameters>>&
get_multi_swarm_fields(){
    return FIELDS;
}

MultiSwarmMethod find_multi_swarm_method(const std::string& name){
    return method_settings::find_method("multi-swarm", METHODS, name).method;
}


MultiSwarmParameters resolve_multi_swarm(const MultiSwarmSettings& settings, size_t ndims){
    const MultiSwarmMethodInfo& info {get_multi_swarm_info(settings.method)};
    MultiSwarmParameters parameters {
        method_settings::resolve_parameters("multi-swarm", info, FIELDS, settings)
    };
    if(!info.has_parts){
        return parameters;
    }

    if(!settings.n_swarms){
        const size_t rounded_up {(ndims + DIMS_PER_SWARM - 1) / DIMS_PER_SWARM};
        const size_t at_least {std::min<size_t>(ndims, 2)};
        parameters.n_swarms = static_cast<double>(std::max(rounded_up, at_least));
        return parameters;
    }
    if(!(parameters.n_swarms >= 1.0 && parameters.n_swarms <= static_cast<double>(ndims))
       || parameters.n_swarms != std::floor(parameters.n_swarms)){
        throw std::invalid_argument(
            "Multi-swarm: n_swarms must be a whole number from 1 to the number of dimensions ("
            + std::to_string(ndims) + ")!"
        );
    }
    return parameters;
}


std::string describe_multi_swarm(const MultiSwarmSettings& settings){
    const MultiSwarmMethodInfo& info {get_multi_swarm_info(settings.method)};
    std::string text {method_settings::describe_settings(info, FIELDS, settings)};
    if(info.has_parts && !settings.n_swarms){
        //The real default is only known together with the number of dimensions.
        const std::string placeholder {"n_swarms=0"};
        text.replace(text.find(placeholder), placeholder.size(), "n_swarms=auto");
    }
    return text;
}


size_t count_swarms(const MultiSwarmParameters& parameters){
    const MultiSwarmMethodInfo& info {get_multi_swarm_info(parameters.method)};
    return (info.has_parts ? static_cast<size_t>(parameters.n_swarms) : 0)
        + (info.has_full_swarm ? 1 : 0);
}

size_t count_swarms_per_turn(const MultiSwarmParameters& parameters){
    return parameters.parallel_swarms != 0.0 ? count_swarms(parameters) : 1;
}


std::vector<SwarmPart> split_dimensions(
    const MultiSwarmParameters& parameters,
    size_t ndims,
    size_t nparticles
){
    const MultiSwarmMethodInfo& info {get_multi_swarm_info(parameters.method)};
    std::vector<SwarmPart> parts;

    if(info.has_parts){
        const size_t nparts {static_cast<size_t>(parameters.n_swarms)};
        const size_t larger_parts {ndims % nparts};
        size_t first_dim {0};
        for(size_t k = 0; k < nparts; ++k){
            const size_t part_ndims {ndims / nparts + (k < larger_parts ? 1 : 0)};
            parts.push_back({
                .first_dim = first_dim,
                .ndims = part_ndims,
                .first_particle = parts.size() * nparticles,
                .needs_context = true,
            });
            first_dim += part_ndims;
        }
    }
    if(info.has_full_swarm){
        parts.push_back({
            .first_dim = 0,
            .ndims = ndims,
            .first_particle = parts.size() * nparticles,
            .needs_context = false,
        });
    }
    return parts;
}


SwarmContext::SwarmContext(
    const MultiSwarmParameters& parameters,
    size_t ndims,
    double* shared_memory
)
    : owned_memory(shared_memory ? 0 : memory_size(parameters, ndims)){

    if(!get_multi_swarm_info(parameters.method).has_parts){
        return;
    }
    //Place the arrays one after another in the block, in the same order as in memory_size.
    double* memory {shared_memory ? shared_memory : owned_memory.data()};
    position = {memory, ndims};
    physical = {memory + round_to_cache_line(ndims), ndims};
    value = {memory + 2 * round_to_cache_line(ndims), 1};
    overwritten_particle = {
        reinterpret_cast<std::uint64_t*>(value.data() + 1),
        count_swarms(parameters)
    };
}


size_t SwarmContext::memory_size(const MultiSwarmParameters& parameters, size_t ndims){
    if(!get_multi_swarm_info(parameters.method).has_parts){
        return 0;
    }
    return 2 * round_to_cache_line(ndims)                     //position and physical
        + round_to_cache_line(1 + count_swarms(parameters));  //value and overwritten_particle
}


void SwarmContext::replace_part(
    const SwarmPart& part,
    const double* part_position,
    const std::vector<double>& search_lo,
    const std::vector<double>& search_hi
){
    for(size_t d = 0; d < part.ndims; ++d){
        position[part.first_dim + d] = part_position[d];
        physical[part.first_dim + d] =
            search_lo[d] + part_position[d] * (search_hi[d] - search_lo[d]);
    }
}


double draw_exchange(
    std::uint64_t stream_start,
    int iteration,
    size_t swarm_idx,
    size_t nswarms
){
    const std::uint64_t place {static_cast<std::uint64_t>(iteration) * nswarms + swarm_idx};
    return wyrand::draw_unit(stream_start, FIRST_EXCHANGE_DRAW + place);
}
