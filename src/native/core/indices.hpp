#pragma once

#include <type_traits>

namespace gbkfit {

template<typename T> constexpr T
index_2d_to_1d(T idx0, T idx1, T dim0)
{
    static_assert(std::is_integral_v<T>);

    return idx0 + idx1 * dim0;
}

template<typename T> constexpr T
index_3d_to_1d(T idx0, T idx1, T idx2, T dim0, T dim1)
{
    static_assert(std::is_integral_v<T>);

    return idx0 + idx1 * dim0 + idx2 * dim0 * dim1;
}

} // namespace gbkfit
