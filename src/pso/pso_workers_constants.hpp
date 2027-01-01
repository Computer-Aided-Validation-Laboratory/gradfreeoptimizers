/**
 * @file pso_workers_constants.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Constants for sharing memory between threads and worker processes.
 *
 * They only affect the speed, not the results.
 *
 * @version 0.1
 * @date 2026-12-22
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once
#include <chrono>
#include <cstddef>

namespace pso_workers {

//Size of a cache line, the unit in which cores exchange memory. If two cores write to different
//variables on the same line, each write makes the other core reload the line ("false sharing").
//Data written by different threads or processes is therefore placed on different lines. 64 bytes is
//the size on x86 and most ARM processors.
inline constexpr size_t CACHE_LINE_BYTES {64};

//Number of doubles rounded up to a whole number of cache lines.
constexpr size_t round_to_cache_line(size_t doubles){
    constexpr size_t per_line {CACHE_LINE_BYTES / sizeof(double)};
    return (doubles + per_line - 1) / per_line * per_line;
}

//A worker that waits for the others checks repeatedly whether it can continue:
//  1. SPIN_ROUNDS times without a pause. Reacts fastest, but keeps the core busy.
//  2. YIELD_ROUNDS times, offering the core to other programs in between.
//  3. Then every SLEEP_TIME, which frees the core but reacts later. Windows cannot sleep for less
//     than about 0.5 ms, see short_sleep.hpp.
//Waiting usually ends in the first step. The others matter when a worker is held up for longer,
//e.g. by a slow call of the objective.
inline constexpr int SPIN_ROUNDS {2000};
inline constexpr int YIELD_ROUNDS {2000};
inline constexpr std::chrono::microseconds SLEEP_TIME {50};

} //namespace pso_workers
