# A stand-alone CMake project that uses an installed boxwood:
#
#   cmake --install build/release --prefix /opt/boxwood          # in the boxwood repository
#   cmake -S examples/02-cpp-serving -B build/example -DCMAKE_PREFIX_PATH=/opt/boxwood
#   cmake --build build/example && build/example/main examples/models/binary
#
# Without installing, add_subdirectory(<boxwood> boxwood EXCLUDE_FROM_ALL) defines the same target
# boxwood::boxwood.
cmake_minimum_required(VERSION 3.21)
project(boxwood_serve CXX)

find_package(boxwood 0.1 CONFIG REQUIRED)

add_executable(main main.cpp)
target_compile_features(main PRIVATE cxx_std_20)
target_link_libraries(main PRIVATE boxwood::boxwood)
