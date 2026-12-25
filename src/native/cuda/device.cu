#include "cuda/launch.cuh"
#include "kernels.hpp"

namespace gbkfit::kernels {

DeviceScope::DeviceScope(int device)
    : m_device(device)
{
    cuda::check(cudaGetDevice(&m_previous), "cudaGetDevice");
    if (m_device != m_previous)
        cuda::check(cudaSetDevice(m_device), "cudaSetDevice");
}

DeviceScope::~DeviceScope()
{
    // A destructor cannot throw; an error shows at the next call
    if (m_device != m_previous)
        cudaSetDevice(m_previous);
}

} // namespace gbkfit::kernels
