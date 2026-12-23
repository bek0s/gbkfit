#pragma once

#include <cstdint>
#include <type_traits>

namespace gbkfit {

// Philox4x32-10, the counter-based random number generator of
// Salmon et al. (2011), as in the Random123 library and cuRAND.
// It maps a 128-bit counter and a 64-bit key to 128 random bits.
struct Philox4x32
{
    static constexpr std::uint32_t M0 = 0xD2511F53;
    static constexpr std::uint32_t M1 = 0xCD9E8D57;
    static constexpr std::uint32_t W0 = 0x9E3779B9;
    static constexpr std::uint32_t W1 = 0xBB67AE85;

    std::uint32_t values[4];

    constexpr Philox4x32(const std::uint32_t (&counter)[4],
                         std::uint32_t key0, std::uint32_t key1)
        : values{counter[0], counter[1], counter[2], counter[3]}
    {
        round(key0, key1);
        for (int i = 1; i < 10; ++i)
        {
            key0 += W0;
            key1 += W1;
            round(key0, key1);
        }
    }

private:

    constexpr void
    round(std::uint32_t key0, std::uint32_t key1)
    {
        const std::uint64_t product0 = std::uint64_t{M0} * values[0];
        const std::uint64_t product1 = std::uint64_t{M1} * values[2];
        const auto hi0 = std::uint32_t(product0 >> 32);
        const auto lo0 = std::uint32_t(product0);
        const auto hi1 = std::uint32_t(product1 >> 32);
        const auto lo1 = std::uint32_t(product1);
        const std::uint32_t c1 = values[1];
        const std::uint32_t c3 = values[3];
        values[0] = hi1 ^ c1 ^ key0;
        values[1] = lo1;
        values[2] = hi0 ^ c3 ^ key1;
        values[3] = lo0;
    }
};

// The R_4 sequence of Roberts (2018): point k of it is the fractional
// part of k alpha, of alpha_i = phi^-i (i = 1 to 4) and phi the root of
// x^5 = x + 1 (here as fractions of 2^64). Its first n points cover the
// unit 4-cube more evenly than n random points, for any n.
inline constexpr int QUASI_DIMS = 4;

constexpr std::uint64_t
quasi_alpha(int i)
{
    switch (i) {
    case 0: return 0xDB4F0B9175AE2165;
    case 1: return 0xBBE0563303A4615F;
    case 2: return 0xA0F2EC75A1FE1575;
    default: return 0x89E182857D9ED688;
    }
}

// A stream of uniform random numbers in the open interval (0, 1).
//
// Each stream is identified by a seed and a stream index, within a group
// of streams (e.g., a Monte Carlo cloud, by its index in its pool and the
// index of the pool). Because the numbers are a function of the seed,
// the group, the stream index, and the position in the stream only, the
// results do not depend on how the work is split between threads, and
// the host and cuda code draw the same numbers.
//
// A quasi-random stream gives instead, as its first QUASI_DIMS numbers,
// the coordinates of point stream of the R_4 sequence, shifted by a
// random vector of the seed and the group (the same for all the streams
// of a group: a Cranley-Patterson rotation, so that each number is
// uniform), and then random numbers as above: the streams of a group
// (e.g. the clouds of a pool) are then spread more evenly than at
// random, and the first n of them are, for any n.
//
// References
// Roberts, M. 2018, "The unreasonable effectiveness of quasirandom
// sequences" (extremelearning.com.au)
// Cranley, R., & Patterson, T. N. L. 1976, SIAM J. Numer. Anal., 13, 904
template<typename T>
struct RNG
{
    static_assert(std::is_floating_point_v<T>);

    constexpr RNG(
            std::uint32_t seed, std::uint32_t stream, std::uint32_t group = 0,
            bool quasi = false)
        : seed(seed), stream(stream), group(group),
          dims(quasi ? QUASI_DIMS : 0) {}

    constexpr T
    operator()(void)
    {
        if (dim < dims) {
            return quasi_next();
        }
        // Random bits, centred in their interval: never 0 or 1. One bit
        // less than the mantissa holds, so that the centres are exact (with
        // 24 bits in a float, the last, 1 - 2^-25, rounds to 1).
        if constexpr (sizeof(T) <= 4) {
            return (T(next() >> 9) + T{0.5}) * T{0x1p-23};
        } else {
            const std::uint64_t hi = next() >> 6;
            const std::uint64_t lo = next() >> 6;
            return (T((hi << 26) | lo) + T{0.5}) * T{0x1p-52};
        }
    }

private:

    constexpr T
    quasi_next(void)
    {
        // The shift of the group (of its own key, apart from the random
        // numbers), in the buffer of the random numbers, which it leaves
        // to be filled at their first draw (index stays 4)
        if (dim == 0)
        {
            const std::uint32_t counter[4] = {0, group, 0, 0};
            const Philox4x32 philox(counter, seed, 1);
            for (int i = 0; i < 4; ++i)
                buffer[i] = philox.values[i];
        }
        const std::uint64_t x = (std::uint64_t{buffer[dim]} << 32)
                + std::uint64_t{stream} * quasi_alpha(dim);
        ++dim;
        // As the random numbers: centred in their interval
        if constexpr (sizeof(T) <= 4) {
            return (T(x >> 41) + T{0.5}) * T{0x1p-23};
        } else {
            return (T(x >> 12) + T{0.5}) * T{0x1p-52};
        }
    }

    constexpr std::uint32_t
    next(void)
    {
        if (index == 4)
        {
            const std::uint32_t counter[4] = {block++, group, stream, 0};
            const Philox4x32 philox(counter, seed, 0);
            for (int i = 0; i < 4; ++i)
                buffer[i] = philox.values[i];
            index = 0;
        }
        return buffer[index++];
    }

    std::uint32_t seed;
    std::uint32_t stream;
    std::uint32_t group;
    std::uint32_t block = 0;
    std::uint32_t buffer[4] = {0, 0, 0, 0};
    int index = 4;
    int dims = 0;
    int dim = 0;
};

} // namespace gbkfit
