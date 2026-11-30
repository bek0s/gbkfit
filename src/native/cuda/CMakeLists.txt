
find_package(CUDAToolkit REQUIRED)

# NOMINSIZE: nanobind optimises for size by default; we want speed
nanobind_add_module(
  _cuda
  STABLE_ABI
  NB_STATIC
  NOMINSIZE
  src/bindings.cpp
  src/wrapper.cu
  # The kernels of each family are in files of their own, so that they
  # compile in parallel
  src/dmodel.cu
  src/gmodel.cu
  src/gmodel_mcdisk.cu
  src/gmodel_smdisk.cu
  src/lensing.cu
  src/objective.cu
  src/orbits.cu
)

target_include_directories(
  _cuda
  PRIVATE
  include
  ${PROJECT_SOURCE_DIR}/src/native/bindings/include
)

# Link the CUDA runtime statically, so that the module only needs the
# NVIDIA driver at run time and can be shipped inside a wheel
target_link_libraries(
  _cuda
  PRIVATE
  gbkfit::core
  CUDA::cudart_static
)

target_compile_features(
  _cuda
  PRIVATE
  cuda_std_20
)

# Compress all the GPU code of the module (nvcc leaves the kernels it
# deems small as they are)
target_compile_options(
  _cuda
  PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin=-compress-all>
)

target_compile_definitions(
  _cuda
  PRIVATE
  EXTENSION_NAME=_cuda
)

install(TARGETS _cuda LIBRARY DESTINATION gbkfit/driver/drivers/cuda)
