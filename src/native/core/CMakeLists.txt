
# Header-only code shared by the host and cuda modules. Its headers, and
# those of the modules, are included by their paths from src/native.

add_library(gbkfit_core INTERFACE)
add_library(gbkfit::core ALIAS gbkfit_core)

target_include_directories(gbkfit_core INTERFACE ${PROJECT_SOURCE_DIR}/src/native)

target_compile_features(gbkfit_core INTERFACE cxx_std_20)
