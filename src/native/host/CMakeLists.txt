
# The kernels need OpenMP 3.x; with MSVC, that means /openmp:llvm
set(OpenMP_RUNTIME_MSVC llvm)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(Threads REQUIRED)

# NB_DOMAIN: the modules of the drivers bind the same C++ types, which
# nanobind would share between them
# NOMINSIZE: nanobind optimises for size by default; we want speed
nanobind_add_module(
  _host
  STABLE_ABI
  NB_STATIC
  NB_DOMAIN gbkfit_host
  NOMINSIZE
  bar.cpp
  cloud_disk.cpp
  cone.cpp
  cubes.cpp
  device.cpp
  lensing.cpp
  module.cpp
  moments.cpp
  objective.cpp
  orbits.cpp
  smooth_disk.cpp
  spheroid.cpp
  trait_values.cpp
  transfer.cpp
)

target_include_directories(
  _host
  PRIVATE
  ${PROJECT_SOURCE_DIR}/src/native/third_party/pocketfft
)

target_link_libraries(
  _host
  PRIVATE
  gbkfit::core
  OpenMP::OpenMP_CXX
  Threads::Threads
)

target_compile_definitions(
  _host
  PRIVATE
  EXTENSION_NAME=_host
)

install(TARGETS _host LIBRARY DESTINATION gbkfit/driver/drivers/host)
