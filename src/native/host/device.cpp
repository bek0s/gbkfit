#include "kernels.hpp"

namespace gbkfit::kernels {

DeviceScope::DeviceScope(int device)
    : m_device(device)
    , m_previous(device)
{
}

DeviceScope::~DeviceScope() = default;

} // namespace gbkfit::kernels
