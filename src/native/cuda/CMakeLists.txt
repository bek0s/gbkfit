
find_package(CUDAToolkit REQUIRED)

# The kernels, in a library apart from their bindings: they know nothing
# of Python, so that a change of it, or of nanobind, leaves them as they
# are
add_library(
  gbkfit_cuda
  STATIC
  src/dmodel.cu
  src/gmodel.cu
  src/gmodel_smdisk.cu
  src/lensing.cu
  src/objective.cu
  src/orbits.cu
  src/wrapper.cu
)

# Add the kernels of src/<family>.cuh for some template arguments, in a
# file of their own (see src/instance.cu.in). The kernels of the
# components take long to compile, and those of one file compile one
# after the other: in many files, they compile at once.
function(add_instance FAMILY)
  list(JOIN ARGN ", " ARGUMENTS)
  list(JOIN ARGN "_" NAME)
  set(FILE ${CMAKE_CURRENT_BINARY_DIR}/instances/${FAMILY}_${NAME}.cu)
  configure_file(src/instance.cu.in ${FILE} @ONLY)
  target_sources(gbkfit_cuda PRIVATE ${FILE})
endfunction()

foreach(T float double)
  # The variants of the smooth disk (see with_disk_kernel)
  foreach(OUT Light Dimmed Fields)
    foreach(FULL false true)
      foreach(SEARCH false true)
        foreach(THICK false true)
          add_instance(gmodel_smdisk ${T} ${OUT} ${FULL} ${SEARCH} ${THICK})
        endforeach()
      endforeach()
    endforeach()
  endforeach()
  add_instance(gmodel_mcdisk ${T})
  add_instance(gmodel_smcone ${T})
  add_instance(gmodel_smspheroid ${T})
endforeach()

target_include_directories(
  gbkfit_cuda
  PUBLIC
  include
  PRIVATE
  src
)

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

# NOMINSIZE: nanobind optimises for size by default; we want speed
nanobind_add_module(
  _cuda
  STABLE_ABI
  NB_STATIC
  NOMINSIZE
  src/bindings.cpp
)

target_include_directories(
  _cuda
  PRIVATE
  ${PROJECT_SOURCE_DIR}/src/native/bindings/include
)

target_link_libraries(_cuda PRIVATE gbkfit_cuda)

target_compile_definitions(_cuda PRIVATE EXTENSION_NAME=_cuda)

install(TARGETS _cuda LIBRARY DESTINATION gbkfit/driver/drivers/cuda)
