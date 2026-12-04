/**
 * @file pso.cpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Particle swarm optimizer (implementation).
 *
 * The Python binding lives in pso_bindings.cpp.
 *
 * @version 0.1
 * @date 2026-11-16
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "pso.hpp"

void gbinitializer(GBSwarmTopology& swarmState, unsigned long long seed, double vmax){

    //Block 0 of the run's random stream: per particle and dimension a position, then a velocity.
    //The velocity is drawn even for vmax = 0, so the positions never depend on vmax.
    const size_t d {swarmState.d};
    const std::uint64_t start {wyrand::stream_start(seed)};
    for(size_t n_ = 0; n_ < swarmState.n; n_++){
        const std::uint64_t first {pso_detail::first_draw(d, 0, n_)};
        for(size_t d_ = 0; d_ < d; d_++){
            const size_t index {n_ * d + d_};
            swarmState.pos[index] = wyrand::draw_unit(start, first + 2 * d_);                         //Uniform on [0, 1).
            swarmState.vel[index] = -vmax + 2.0 * vmax * wyrand::draw_unit(start, first + 2 * d_ + 1);  //Uniform on [-vmax, vmax).
        }
    }
}


void reflect_unit(double& x, double& v){

    //Check x < 0.0 bound
    if(x < 0.0){
        x = 0.0;    //Component gets set to 0.
        v = -v;     //Velocity gets flipped to act like it bounced back.
    }

    //Similar for other condition.
    else if(x > 1.0){
        x = 1.0;    //Component gets set to 1.0
        v = -v;     //Velocity gets flipped.
    }

}
