/**
 * @file best_intervals.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief The interval that the personal bests of a swarm cover in every dimension.
 *
 * Every thread or worker process has its own BestIntervals and includes the personal bests of the
 * particles it handles. At the end of the iteration, one thread merges them into the intervals of
 * the whole swarm. Minimum and maximum do not depend on the order, so neither does the result.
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
#include <limits>

#include "../pso_workers_constants.hpp"

/**
 * @brief Lowest and highest coordinate of some personal bests, per dimension.
 *
 * Only a view: the memory belongs to the caller, e.g. so that worker processes can share it.
 */
struct BestIntervals {
    double* lo {nullptr};  //Lowest coordinate, one per dimension.
    double* hi {nullptr};  //Highest coordinate, one per dimension.
    size_t ndims {0};

    /**
     * @brief Intervals without memory, for learning methods that do not use them.
     */
    BestIntervals() = default;

    /**
     * @brief View existing memory without initializing it, see reset.
     *
     * @param memory Block of memory_size(ndims_) doubles. It must outlive this object.
     */
    BestIntervals(double* memory, size_t ndims_)
        : lo(memory),
          hi(memory + pso_workers::round_to_cache_line(ndims_)),
          ndims(ndims_){
    }

    /**
     * @brief Number of doubles needed. A whole number of cache lines, so that threads with
     * neighbouring blocks do not slow each other down.
     */
    static size_t memory_size(size_t ndims){
        return 2 * pso_workers::round_to_cache_line(ndims);
    }

    /**
     * @brief Start again without any personal best.
     */
    void reset(){
        std::fill(lo, lo + ndims, std::numeric_limits<double>::infinity());
        std::fill(hi, hi + ndims, -std::numeric_limits<double>::infinity());
    }

    /**
     * @brief Include one personal best.
     *
     * @param position Its position (ndims values).
     */
    void include(const double* position){
        for(size_t d = 0; d < ndims; ++d){
            lo[d] = std::min(lo[d], position[d]);
            hi[d] = std::max(hi[d], position[d]);
        }
    }

    /**
     * @brief Include a particle that has no personal best yet. It could be anywhere, so the
     * intervals become infinitely wide.
     */
    void include_unknown(){
        std::fill(lo, lo + ndims, -std::numeric_limits<double>::infinity());
        std::fill(hi, hi + ndims, std::numeric_limits<double>::infinity());
    }

    /**
     * @brief Include everything that another object has included.
     */
    void merge(const BestIntervals& other){
        for(size_t d = 0; d < ndims; ++d){
            lo[d] = std::min(lo[d], other.lo[d]);
            hi[d] = std::max(hi[d], other.hi[d]);
        }
    }
};
