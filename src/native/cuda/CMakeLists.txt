
find_package(CUDAToolkit REQUIRED)

# The kernels, in a library apart from their bindings: they know nothing
# of Python, so that a change of it, or of nanobind, leaves them as they
# are
add_library(
  gbkfit_cuda
  STATIC
  cubes.cu
  device.cu
  lensing.cu
  moments.cu
  objective.cu
  orbits.cu
  smooth_disk.cu
  trait_values.cu
  transfer.cu
)

# Add the kernels of <family>.cuh for some template arguments, in a
# file of their own (see instance.cu.in). The kernels of the
# components take long to compile, and those of one file compile one
# after the other: in many files, they compile at once.
function(add_instance FAMILY)
  list(JOIN ARGN ", " ARGUMENTS)
  list(JOIN ARGN "_" NAME)
  set(FILE ${CMAKE_CURRENT_BINARY_DIR}/instances/${FAMILY}_${NAME}.cu)
  configure_file(instance.cu.in ${FILE} @ONLY)
  target_sources(gbkfit_cuda PRIVATE ${FILE})
endfunction()

foreach(T float double)
  # The variants of the smooth disk (see with_disk_kernel)
  foreach(OUT Light Dimmed Fields)
    foreach(RARE false true)
      foreach(SEARCH false true)
        foreach(THICK false true)
          add_instance(smooth_disk ${T} ${OUT} ${RARE} ${SEARCH} ${THICK})
        endforeach()
      endforeach()
    endforeach()
  endforeach()
  add_instance(cloud_disk ${T})
  add_instance(cone ${T})
  add_instance(spheroid ${T})
  add_instance(bar ${T})
endforeach()

# Link the CUDA runtime statically, so that the module only needs the
# NVIDIA driver at run time and can be shipped inside a wheel
target_link_libraries(
  gbkfit_cuda
  PUBLIC
  gbkfit::core
  CUDA::cudart_static
)

target_compile_features(gbkfit_cuda PRIVATE cuda_std_20)

# Compress all the GPU code of the module (nvcc leaves the kernels it
# deems small as they are)
target_compile_options(
  gbkfit_cuda
  PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin=-compress-all>
)

# Part of a Python module, which shows none of its symbols
set_target_properties(
  gbkfit_cuda
  PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)

# NB_DOMAIN: the modules of the drivers bind the same C++ types, which
# nanobind would share between them
# NOMINSIZE: nanobind optimises for size by default; we want speed
nanobind_add_module(
  _cuda
  STABLE_ABI
  NB_STATIC
  NB_DOMAIN gbkfit_cuda
  NOMINSIZE
  module.cpp
)

target_link_libraries(_cuda PRIVATE gbkfit_cuda)

target_compile_definitions(_cuda PRIVATE EXTENSION_NAME=_cuda)

install(TARGETS _cuda LIBRARY DESTINATION gbkfit/driver/drivers/cuda)
