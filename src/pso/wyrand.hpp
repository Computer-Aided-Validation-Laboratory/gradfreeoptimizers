/**
 * @file wyrand.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Random number stream of the optimizer: wyrand, read at any position.
 *
 * wyrand (from wyhash, Wang Yi, public domain) keeps one 64-bit state, started from the seed by
 * stream_start(). Every call adds the odd constant STEP to it (a Weyl sequence, period 2^64) and
 * returns the state scrambled by mix(). The state after k + 1 calls is exactly
 * start + (k + 1) * STEP (mod 2^64), so number k of the stream can be computed directly, without
 * generating the numbers before it. The optimizer uses this to give every random number of a run a
 * fixed position (see pso_detail::first_draw in pso.hpp): no generator is built, no state is
 * stored, and every thread computes the same numbers.
 *
 * Integer arithmetic only, so every compiler and platform gives identical numbers.
 *
 * @version 0.2
 * @date 2026-12-04
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once
#include <cstdint>
#if !defined(__SIZEOF_INT128__) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace wyrand {

//Constants of wyhash final version 4.3 (github.com/wangyi-fudan/wyhash, public domain): _wyp[0] and
//_wyp[1].

//Weyl increment of the state (odd: full period 2^64).
inline constexpr std::uint64_t STEP {0x2d358dccaa6c78a5ull};
//XORed into the second factor of the mix.
inline constexpr std::uint64_t MIX {0x8bb84b93962eacc9ull};

//64 x 64 -> 128 bit multiply, folded back to 64 bits by XORing the two halves (wyhash's _wymix,
//default mode).
inline std::uint64_t mix(std::uint64_t a, std::uint64_t b){
#if defined(__SIZEOF_INT128__)
    const unsigned __int128 product {static_cast<unsigned __int128>(a) * b};
    return static_cast<std::uint64_t>(product) ^ static_cast<std::uint64_t>(product >> 64);
#else
    std::uint64_t high;
    const std::uint64_t low {_umul128(a, b, &high)};
    return low ^ high;
#endif
}

//Start state of the stream for a user seed: the seed spread over all 2^64 states by splitmix64's
//finalizer (Stafford's Mix13). Seeding wyrand with the raw seed would start seeds that differ by a
//small amount (or by 2^32) at nearby states, and their streams are then strongly correlated
//(measured: -0.25 for seeds s and s + 1). The finalizer is a bijection, so different seeds still
//always give different streams.
inline std::uint64_t stream_start(std::uint64_t seed){
    seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ull;
    seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebull;
    return seed ^ (seed >> 31);
}

//Number k (k = 0, 1, 2, ...) of the wyrand stream started at state start, without generating the
//ones before it. Identical to calling wyrand k + 1 times: the state after k + 1 steps is
//start + (k + 1) * STEP (mod 2^64).
inline std::uint64_t draw_bits(std::uint64_t start, std::uint64_t k){
    const std::uint64_t state {start + (k + 1) * STEP};
    return mix(state, state ^ MIX);
}

//The same number as a double uniform on [0, 1): the top 53 bits times 2^-53, so never 1.0.
//(Upstream wy2u01 keeps 52 bits; 53 is the full precision of a double.)
inline double draw_unit(std::uint64_t start, std::uint64_t k){
    return static_cast<double>(draw_bits(start, k) >> 11) * 0x1.0p-53;
}

//Number of the cell that belongs to a pair (block, particle): Cantor's pairing,
//(b + j)(b + j + 1) / 2 + j. Every pair gets a different one, whatever the swarm size and the
//iteration count. The numbers of a cell sit next to each other in the stream.
inline std::uint64_t calc_cell(std::uint64_t block, std::uint64_t particle_idx){
    const std::uint64_t diagonal {block + particle_idx};
    //diagonal * (diagonal + 1) is even: exact.
    return diagonal * (diagonal + 1) / 2 + particle_idx;
}

} //namespace wyrand
