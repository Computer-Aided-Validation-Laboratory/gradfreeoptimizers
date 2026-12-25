/**
 * @file pso_workers_constants.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Fixed values the shared-memory worker processes rely on (pso_workers.hpp).
 *
 * None of these change results, only speed. Users cannot set them.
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

//Bytes in one cache line, the unit in which cores share memory. When two cores write variables on
//the same line, each write forces the other core to fetch the line again ("false sharing").
//Variables that different workers write are therefore kept on different lines. 64 bytes on every
//current x86 and most ARM processors.
inline constexpr size_t CACHE_LINE_BYTES {64};

//Round a number of doubles up to whole cache lines.
constexpr size_t round_to_cache_line(size_t doubles){
    constexpr size_t per_line {CACHE_LINE_BYTES / sizeof(double)};
    return (doubles + per_line - 1) / per_line * per_line;
}

//A worker that finished its particles waits for the others in three steps:
//  1. SPIN_ROUNDS checks in a tight loop. Reacts fastest, but keeps the core busy.
//  2. YIELD_ROUNDS checks that offer the core to other programs in between.
//  3. Checks every SLEEP_TIME, which frees the core but reacts late.
//Most waits end within the first step. The later steps only matter when another worker is much
//slower, e.g. inside a long objective call, so a waiting worker does not burn a core that another
//program could use.
inline constexpr int SPIN_ROUNDS {2000};
inline constexpr int YIELD_ROUNDS {2000};
inline constexpr std::chrono::microseconds SLEEP_TIME {50};

} //namespace pso_workers
