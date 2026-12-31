/**
 * @file pso.cpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Particle swarm optimizer (implementation): initialization of the swarm.
 *
 * The optimization loop is in pso.hpp.
 *
 * @version 0.1
 * @date 2026-11-16
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "pso.hpp"

GBSwarmTopology::GBSwarmTopology(
    size_t nparticles_,
    size_t ndims_,
    unsigned long long seed,
    double initial_velocity_rate,
    double max_velocity_rate
)
    : GBSwarmTopology(nparticles_, ndims_, nullptr){
    initialize(seed, initial_velocity_rate, max_velocity_rate);
}

void GBSwarmTopology::initialize(
    unsigned long long seed,
    double initial_velocity_rate,
    double max_velocity_rate
){

    std::fill(pbest_pos.begin(), pbest_pos.end(), 0.0);
    std::fill(pbest_val.begin(), pbest_val.end(), std::numeric_limits<double>::infinity());
    std::fill(gbest_pos.begin(), gbest_pos.end(), 0.0);
    gbest_val = std::numeric_limits<double>::infinity();

    //Block 0 of the random stream has two numbers per dimension: position and velocity. The
    //velocity is drawn even if its rate is 0, so the positions do not depend on the rate.
    const std::uint64_t start {wyrand::stream_start(seed)};
    for(size_t particle_idx = 0; particle_idx < nparticles; ++particle_idx){
        const std::uint64_t first {pso_detail::first_draw(ndims, 0, particle_idx)};
        for(size_t d = 0; d < ndims; ++d){
            const size_t index {particle_idx * ndims + d};
            pos[index] = wyrand::draw_unit(start, first + 2 * d);  //Uniform on [0, 1).

            //Uniform on [-rate, rate), then clamped like every other velocity.
            const double velocity {
                -initial_velocity_rate
                + 2.0 * initial_velocity_rate * wyrand::draw_unit(start, first + 2 * d + 1)
            };
            vel[index] = std::clamp(velocity, -max_velocity_rate, max_velocity_rate);
        }
    }
}
