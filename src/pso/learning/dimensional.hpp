/**
 * @file dimensional.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Learn step of the dimensional learning strategy (Xu et al. 2019).
 *
 * A particle builds its own exemplar by trial and error. The exemplar starts as its personal best.
 * Then, one dimension after the other, the coordinate of the global best is tried instead, and kept
 * if the objective value gets better. The exemplar is therefore never worse than the personal best.
 *
 * Every trial is one evaluation of the objective, so a particle that learns costs up to ndims
 * additional evaluations.
 *
 * @version 0.1
 * @date 2026-12-31
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once
#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

#include "../pso_workers_constants.hpp"
#include "learning.hpp"

/**
 * @brief The swarm data that the learn step reads. It must not change during the step.
 */
struct LearnInput {
    std::span<const double> pbest_pos;  //Personal best positions, at particle_idx * ndims + d.
    std::span<const double> pbest_val;  //Personal best values, one per particle.
    std::span<const double> gbest_pos;  //Global best position (ndims values).
    const double* search_lo;            //Lower bounds in physical coordinates (ndims values).
    const double* search_hi;            //Upper bounds in physical coordinates (ndims values).
};

/**
 * @brief A particle that is learning.
 */
struct Learner {
    size_t particle_idx;
    size_t d;      //Dimension it tries next.
    double value;  //Objective value of its exemplar so far.
};

/**
 * @brief List of learners, reused in every iteration. Every thread needs its own, on its own cache
 * line.
 */
struct alignas(pso_workers::CACHE_LINE_BYTES) LearnerList {
    std::vector<Learner> learners;
};

/**
 * @brief Build new exemplars for the particles of a group that improved their personal best in the
 * last iteration. Called before the group moves, not in iteration 0.
 *
 * The particles learn at the same time: their first trials are evaluated in one call of the
 * objective, then their second trials, and so on. This keeps the number of calls low for vectorized
 * objectives. Dimensions in which a particle already equals the global best are skipped, so
 * particles can be in different dimensions, and the calls get smaller as particles finish.
 *
 * Only the data of these particles is modified, so different groups can learn at the same time.
 *
 * @tparam Evaluate Callable with the signature
 * bool f(const double* X, size_t n, size_t ndims, double* values). X holds n positions in physical
 * coordinates (row-major). Returns false to stop the step early, if the run was aborted.
 * @param learning_state State of the learning method.
 * @param input The swarm.
 * @param first First particle of the group.
 * @param count Number of particles in the group.
 * @param evaluate The objective.
 * @param xphys Buffer for the trial positions (count * ndims values).
 * @param fvals Buffer for the values of the trials (count values).
 * @param list List of the calling thread. Its content does not matter.
 * @return Number of evaluations.
 */
template <typename Evaluate>
size_t learn_dimensions(
    LearningState& learning_state,
    const LearnInput& input,
    size_t first,
    size_t count,
    Evaluate&& evaluate,
    double* xphys,
    double* fvals,
    LearnerList& list
){

    const size_t ndims {learning_state.ndims};
    std::vector<Learner>& learners {list.learners};
    learners.clear();

    auto to_physical = [&](double position, size_t d){
        return input.search_lo[d] + position * (input.search_hi[d] - input.search_lo[d]);
    };
    //First dimension from start on in which the exemplar differs from the global best, or ndims.
    auto find_next_dimension = [&](const double* exemplar, size_t start){
        size_t d {start};
        while(d < ndims && exemplar[d] == input.gbest_pos[d]){
            ++d;
        }
        return d;
    };

    //1. Find the learners. Learner k uses row k of xphys, which holds its exemplar in physical
    //   coordinates, apart from the dimension that is being tried.
    for(size_t particle_idx = first; particle_idx < first + count; ++particle_idx){
        const bool has_improved {learning_state.stuck_iterations[particle_idx] == 0};
        if(!has_improved){
            continue;
        }

        double* exemplar {&learning_state.exemplar_pos[particle_idx * ndims]};
        const double* pbest {&input.pbest_pos[particle_idx * ndims]};
        std::copy(pbest, pbest + ndims, exemplar);
        const double value {input.pbest_val[particle_idx]};
        learning_state.exemplar_val[particle_idx] = value;

        const size_t next {find_next_dimension(exemplar, 0)};
        if(next < ndims){
            double* row {xphys + learners.size() * ndims};
            for(size_t d = 0; d < ndims; ++d){
                row[d] = to_physical(exemplar[d], d);
            }
            learners.push_back({particle_idx, next, value});
        }
    }

    //2. Evaluate one trial of every learner per round, until all of them are done. The values are
    //   kept in the list and only copied to exemplar_val at the end, because other threads write to
    //   the same cache lines of exemplar_val.
    size_t evaluations {0};
    while(!learners.empty()){
        for(size_t k = 0; k < learners.size(); ++k){
            const size_t d {learners[k].d};
            xphys[k * ndims + d] = to_physical(input.gbest_pos[d], d);
        }
        if(!evaluate(static_cast<const double*>(xphys), learners.size(), ndims, fvals)){
            return evaluations;
        }
        evaluations += learners.size();

        //Keep or undo the trials. Learners with dimensions left move up to the first rows.
        size_t remaining {0};
        for(size_t k = 0; k < learners.size(); ++k){
            Learner learner {learners[k]};
            const size_t d {learner.d};
            double* exemplar {&learning_state.exemplar_pos[learner.particle_idx * ndims]};
            double* row {xphys + k * ndims};

            //False for NaN, so such a trial is never kept.
            if(fvals[k] < learner.value){
                exemplar[d] = input.gbest_pos[d];
                learner.value = fvals[k];
            }
            else{
                row[d] = to_physical(exemplar[d], d);
            }

            learner.d = find_next_dimension(exemplar, d + 1);
            if(learner.d == ndims){
                learning_state.exemplar_val[learner.particle_idx] = learner.value;
            }
            else{
                if(remaining != k){
                    std::copy(row, row + ndims, xphys + remaining * ndims);
                }
                learners[remaining] = learner;
                ++remaining;
            }
        }
        learners.resize(remaining);
    }
    return evaluations;
}
