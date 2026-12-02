cmake_minimum_required(VERSION 3.21)
project(boxwood VERSION 0.1.0 LANGUAGES CXX)

# Inside another project (add_subdirectory), boxwood builds only the library by default.
option(BOXWOOD_SANITIZE "Add -fsanitize=address,undefined (GCC/Clang only)" OFF)
option(BOXWOOD_PYTHON "Build the Python extension module boxwood._boxwood" ${PROJECT_IS_TOP_LEVEL})
option(BOXWOOD_TESTS "Build the C++ tests" ${PROJECT_IS_TOP_LEVEL})
option(BOXWOOD_FMA "Let the compiler fuse multiply-adds (slightly faster fits, no longer bit-exact)" OFF)
option(BOXWOOD_CUDA "Build the CUDA backend (needs the CUDA toolkit)" OFF)

# The SIMD backends of the target: x86-64 has AVX2 and AVX-512 (checked at run
# time), AArch64 always has NEON. backend.cpp lists only the compiled ones.
include(GNUInstallDirs)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set(BOXWOOD_SIMD x86)
  set(BOXWOOD_SIMD_SOURCES src/kernels/avx2.cpp src/kernels/avx512.cpp src/kernels/avx512_vbmi.cpp
                           src/fit/losses_avx2.cpp)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(BOXWOOD_SIMD neon)
  set(BOXWOOD_SIMD_SOURCES src/kernels/neon.cpp)
else()
  set(BOXWOOD_SIMD none)
  set(BOXWOOD_SIMD_SOURCES)
endif()

add_library(boxwood STATIC
  src/cityhash.cpp
  src/ensemble.cpp
  src/kernel_tables.cpp
  src/thread_pool.cpp
  src/kernels/backend.cpp
  src/kernels/scalar.cpp
  src/kernels/categorical.cpp
  ${BOXWOOD_SIMD_SOURCES}
  src/io/json.cpp
  src/io/import_catboost.cpp
  src/io/serialize.cpp
  src/fit/losses_generic.cpp
  src/fit/optimize.cpp
  src/fit/prune.cpp
  src/fit/refinable.cpp)
add_library(boxwood::boxwood ALIAS boxwood)

# The CUDA backend: cuda.cu with the CUDA toolkit, else stub.cpp (no device).
# The architectures default to the GPU of this machine; set CMAKE_CUDA_ARCHITECTURES
# for others (e.g. "75;80;86;89;90").
if(BOXWOOD_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  target_sources(boxwood PRIVATE src/cuda/cuda.cu)
  set_target_properties(boxwood PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY None
                                           CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  # The static CUDA runtime, linked by every target that links boxwood (also through find_package(boxwood)), so
  # the programs and the Python module need no CUDA library at run time, only the driver.
  find_library(BOXWOOD_CUDART_STATIC NAMES cudart_static HINTS ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES} REQUIRED)
  target_link_libraries(boxwood PUBLIC "${BOXWOOD_CUDART_STATIC}")
  if(UNIX AND NOT APPLE)
    target_link_libraries(boxwood PUBLIC ${CMAKE_DL_LIBS} rt)
  endif()
  # Each host thread gets its own stream, so fits on several threads run side by side.
  target_compile_options(boxwood PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>)
else()
  target_sources(boxwood PRIVATE src/cuda/stub.cpp)
endif()
target_compile_features(boxwood PUBLIC cxx_std_20)
find_package(Threads REQUIRED)
target_link_libraries(boxwood PUBLIC Threads::Threads)
set_target_properties(boxwood PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(boxwood PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_source_files_properties(src/kernels/backend.cpp src/fit/losses_generic.cpp
                            PROPERTIES COMPILE_DEFINITIONS "BOXWOOD_SIMD_${BOXWOOD_SIMD}")
# The SIMD backends are the only files compiled with SIMD flags; they are
# selected at run time by the CPU check in backend.cpp.
# The batch losses of the fit (src/fit/losses.hpp): their loops vectorize only if the compiler may evaluate both
# sides of a select, which -fno-trapping-math allows (it changes no result). The AVX2 build has no -mfma: the
# losses must give the same bits as the generic build.
if(NOT MSVC)
  set_property(SOURCE src/fit/losses_generic.cpp src/fit/losses_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS
               -fno-trapping-math)
endif()
if(BOXWOOD_SIMD STREQUAL "x86")
  set_property(SOURCE src/fit/losses_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS $<IF:$<CXX_COMPILER_ID:MSVC>,/arch:AVX2,-mavx2>)
endif()
if(MSVC)
  set_source_files_properties(src/kernels/avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/kernels/avx512.cpp src/kernels/avx512_vbmi.cpp
    PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
else()
    set_source_files_properties(src/kernels/avx2.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx2;-mfma")
  set_source_files_properties(src/kernels/avx512.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx2;-mfma")
  set_source_files_properties(src/kernels/avx512_vbmi.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vbmi;-mavx512vnni;-mavx2;-mfma")
endif()
# By default no fused multiply-add anywhere: a*b+c stays a rounded multiply and a
# rounded add, as on every platform, and every backend gives the same bits (exp
# and log still come from the system's math library). GCC and Clang fuse by
# default where the CPU has FMA (all of ARM64, x86-64 with -mfma); MSVC's default
# /fp:precise does not fuse. BOXWOOD_FMA=ON lets the compiler fuse; a fit then
# differs in the last bits between builds, and bit_exact() is false.
if(BOXWOOD_FMA)
  set(BOXWOOD_FP_CONTRACT $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:contract,-ffp-contract=fast>)
  target_compile_definitions(boxwood PRIVATE BOXWOOD_FMA=1)
else()
  set(BOXWOOD_FP_CONTRACT $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-ffp-contract=off>)
endif()
target_compile_options(boxwood PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${BOXWOOD_FP_CONTRACT}>)
if(MSVC)
  target_compile_options(boxwood PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
  target_compile_options(boxwood PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
  if(BOXWOOD_SANITIZE)
    target_compile_options(boxwood PUBLIC -fsanitize=address,undefined)
    target_link_options(boxwood PUBLIC -fsanitize=address,undefined)
  endif()
endif()

# cmake --install puts the library, its headers and a CMake package (find_package(boxwood)
# with the target boxwood::boxwood) under the prefix. A pip build (SKBUILD) installs only the
# Python module into the wheel.
if(NOT SKBUILD)
  include(CMakePackageConfigHelpers)
  install(TARGETS boxwood EXPORT boxwoodTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(DIRECTORY include/boxwood DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(EXPORT boxwoodTargets NAMESPACE boxwood:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/boxwood)
  configure_package_config_file(cmake/boxwoodConfig.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/boxwoodConfig.cmake"
                                INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/boxwood)
  write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/boxwoodConfigVersion.cmake"
                                   COMPATIBILITY SameMinorVersion)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/boxwoodConfig.cmake" "${CMAKE_CURRENT_BINARY_DIR}/boxwoodConfigVersion.cmake"
          DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/boxwood)
endif()

if(BOXWOOD_TESTS)
  enable_testing()
  add_executable(boxwood_test tests/cpp/boxwood_test.cpp tests/cpp/count_allocations.cpp)
  target_link_libraries(boxwood_test PRIVATE boxwood)
  target_include_directories(boxwood_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  if(NOT MSVC)
    target_compile_options(boxwood_test PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME boxwood_test COMMAND boxwood_test)
  if(CMAKE_NM AND NOT MSVC)
    add_test(NAME simd_symbols COMMAND "${CMAKE_COMMAND}" -DNM=${CMAKE_NM}
             "-DOBJECTS=$<TARGET_OBJECTS:boxwood>" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_simd_symbols.cmake")
  endif()
endif()

if(BOXWOOD_PYTHON)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE nanobind_result)
  if(NOT nanobind_result EQUAL 0)
    message(FATAL_ERROR "${Python_EXECUTABLE} -m nanobind --cmake_dir failed; "
                       "install nanobind into that interpreter")
  endif()
  find_package(nanobind CONFIG REQUIRED HINTS "${nanobind_DIR}")

  nanobind_add_module(_boxwood NB_STATIC python/src/binding.cpp)
  target_link_libraries(_boxwood PRIVATE boxwood)
  target_compile_options(_boxwood PRIVATE ${BOXWOOD_FP_CONTRACT})

  # The package lives in the build tree only: build/<preset>/python/boxwood holds
  # the module and the copied .py files, so PYTHONPATH=build/<preset>/python works.
  set(BOXWOOD_PY_PKG "${CMAKE_BINARY_DIR}/python/boxwood")
  set_target_properties(_boxwood PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${BOXWOOD_PY_PKG}"
    RUNTIME_OUTPUT_DIRECTORY "${BOXWOOD_PY_PKG}")

  file(GLOB BOXWOOD_PY_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/python/boxwood/*.py")
  # add_custom_command(TARGET) takes no DEPENDS, so let the binding object depend
  # on the .py files: editing one recompiles, relinks and re-runs the copy.
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/python/src/binding.cpp"
    PROPERTIES OBJECT_DEPENDS "${BOXWOOD_PY_SOURCES}")
  add_custom_command(TARGET _boxwood POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            ${BOXWOOD_PY_SOURCES} "${BOXWOOD_PY_PKG}"
    COMMENT "Copying python/boxwood/*.py to ${BOXWOOD_PY_PKG}")

  # pip (pyproject.toml, scikit-build-core) puts the .py files into the wheel
  # itself and takes the module from this install rule.
  if(SKBUILD)
    install(TARGETS _boxwood LIBRARY DESTINATION boxwood)
  endif()
endif()
