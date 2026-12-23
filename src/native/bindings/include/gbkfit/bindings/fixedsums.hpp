#pragma once

#include <string>

#include <gbkfit/utilities/fixedsums.hpp>

#include "gbkfit/bindings/arrays.hpp"

namespace gbkfit::bindings {

// The plane of size sums in fixed point (see gbkfit::fixed_plane) on the
// words of an array (named name, for its error), a row of one word per
// sum or two, of terms whose absolute values add up to at most bound,
// and its flag bad
template<typename T, typename Words, typename Flag> FixedPlane<T>
fixed_plane_of(
        const std::string& name, const Words& words, long long size,
        bool two, double bound, const Flag& bad)
{
    require(words.shape(0) == size_t(size)
            && words.shape(1) == (two ? 2u : 1u),
            name + " needs " + std::to_string(size) + " rows of "
            + (two ? "two words" : "a word"));
    return fixed_plane<T>(words.data(), size, two, bound, bad.data());
}

} // namespace gbkfit::bindings
