/**
 * @file wyrand.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Random number generator (wyrand) that can be read at any position of its stream.
 *
 * wyrand is part of wyhash (Wang Yi, public domain, github.com/wangyi-fudan/wyhash). It has a
 * 64-bit state. Every step adds the constant STEP to the state and returns a scrambled version of
 * it. The state after k + 1 steps is start + (k + 1) * STEP (mod 2^64), so number k of the stream
 * can be calculated directly, without the numbers before it.
 *
 * This lets every random number of a run have a fixed position in one stream (see
 * pso_detail::first_draw in pso.hpp). No generator state has to be stored or shared between
 * threads.
 *
 * Only integer arithmetic is used, so the numbers are the same on every platform.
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

//Constants of wyhash final version 4.3 (_wyp[0] and _wyp[1]).
//Added to the state in every step. It is odd, so the state only repeats after 2^64 steps.
inline constexpr std::uint64_t STEP {0x2d358dccaa6c78a5ull};
//Used to scramble the state, see draw_bits.
inline constexpr std::uint64_t MIX {0x8bb84b93962eacc9ull};

//Multiply two 64-bit numbers and combine the upper and lower half of the 128-bit product with XOR
//(_wymix in wyhash).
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

//Initial state of the stream for a seed. The seed is scrambled with the finalizer of splitmix64
//(Stafford's Mix13), because the streams of nearby seeds would otherwise be strongly correlated.
//Different seeds always give different states.
inline std::uint64_t stream_start(std::uint64_t seed){
    seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ull;
    seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebull;
    return seed ^ (seed >> 31);
}

//Random number k (k = 0, 1, 2, ...) of the stream with the initial state start, as 64 random bits.
inline std::uint64_t draw_bits(std::uint64_t start, std::uint64_t k){
    const std::uint64_t state {start + (k + 1) * STEP};
    return mix(state, state ^ MIX);
}

//Random number k of the stream as a double, uniform on [0, 1). Uses the upper 53 bits, the full
//precision of a double.
inline double draw_unit(std::uint64_t start, std::uint64_t k){
    return static_cast<double>(draw_bits(start, k) >> 11) * 0x1.0p-53;
}

//Number a pair (block, particle) with Cantor's pairing function, (b + j)(b + j + 1) / 2 + j. Every
//pair gets a different number, without knowing the number of particles or iterations in advance.
//Used to give each pair its own section of the random stream.
inline std::uint64_t calc_cell(std::uint64_t block, std::uint64_t particle_idx){
    const std::uint64_t diagonal {block + particle_idx};
    //One of two consecutive numbers is even, so the division by 2 is exact.
    return diagonal * (diagonal + 1) / 2 + particle_idx;
}

//Which section of the random stream belongs to which particle of a swarm. The particles are
//numbered over all swarms of a run, and every particle gets numbers for all dimensions of the
//problem, even if its swarm only uses some of them. All sections then have the same size and cannot
//overlap.
struct ParticleNumbering {
    std::uint64_t total_ndims;     //Number of dimensions of the problem.
    std::uint64_t first_particle;  //Number of the first particle of the swarm.

    //Number of the section of a particle in a block, see calc_cell.
    std::uint64_t get_cell(std::uint64_t block, std::uint64_t particle_idx) const {
        return calc_cell(block, first_particle + particle_idx);
    }
};

} //namespace wyrand
