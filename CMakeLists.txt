# Builds the C++ part of gfo: the Python extension gfo._pso and the C++ example program.
#
# This file is the only place that lists the C++ sources and the compiler flags. It is used by
#
#     pip install .              installs the package, extension included (through
#                                scikit-build-core, see pyproject.toml)
#     python scripts/build.py    builds in place, for work on the C++ code
#     cmake -S . -B build/cmake  plain CMake, e.g. for an IDE
#
# A new .cpp file must be added to gfo_engine below. New headers need no change here.

# 3.20 is the first version that knows C++23.
cmake_minimum_required(VERSION 3.20)
project(gfo LANGUAGES CXX)

# OPTIONS. Set them with -D, e.g. cmake -DGFO_NATIVE=ON.

option(GFO_BUILD_PYTHON "Build the Python extension gfo._pso." ON)
option(GFO_BUILD_EXAMPLE "Build the C++ example program (examples/cpp_example.cpp)." OFF)
option(GFO_OPENMP "Use several threads. Without it, runs use one thread, with the same results." ON)
option(GFO_NATIVE "Optimize for this CPU. The result may not run on other computers." OFF)
option(GFO_IN_PLACE "Put the extension into src/gfo/, next to the Python files." OFF)

# An editable install (pip install -e .) uses the Python files in src/gfo/. The extension has to be
# there as well. Otherwise there would be two copies, and scripts/build.py would update the wrong
# one.
if(SKBUILD_STATE STREQUAL "editable")
    set(GFO_IN_PLACE ON)
endif()

# CMake does not optimize by default.
get_property(has_several_configurations GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT has_several_configurations AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Standard C++ without the extensions of the compiler (-std=c++23, not gnu++23), for all targets.
set(CMAKE_CXX_EXTENSIONS OFF)

# THE ENGINE, shared by the extension and the example.

add_library(gfo_engine STATIC
    src/pso/pso.cpp
    src/pso/pso_diagnostics.cpp
    src/pso/short_sleep.cpp
    src/pso/inertia/inertia.cpp
    src/pso/learning/learning.cpp
    src/pso/multi_swarm/multi_swarm.cpp
)
target_include_directories(gfo_engine PUBLIC src)
target_compile_features(gfo_engine PUBLIC cxx_std_23)
set_target_properties(gfo_engine PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
)

# COMPILER FLAGS. PUBLIC passes them on to the extension and the example: most of the engine is in
# templates in headers, so everything must be compiled in the same way.

if(MSVC)
    message(WARNING "gfo is developed and tested with GCC and Clang. MSVC has not been tested.")
    target_compile_options(gfo_engine PUBLIC /W4 /utf-8)
else()
    # No fused multiply-add: a * b + c rounded once instead of twice gives different results, so
    # runs would depend on the CPU. The tests also compare every bit with a Python version of the
    # engine.
    target_compile_options(gfo_engine PUBLIC -Wall -Wextra -ffp-contract=off)
    if(GFO_NATIVE)
        target_compile_options(gfo_engine PUBLIC -march=native)
    endif()
endif()

if(MINGW)
    # Link the GCC runtime, OpenMP and winpthread statically, so that no DLLs of the compiler are
    # needed at run time.
    target_link_options(gfo_engine PUBLIC -static)
endif()

# OPENMP

if(GFO_OPENMP)
    if(MINGW)
        # find_package would link the DLL of OpenMP by its full path, in spite of -static.
        target_compile_options(gfo_engine PUBLIC -fopenmp)
        target_link_options(gfo_engine PUBLIC -fopenmp)

        # MSYS2 has OpenMP in a package of its own. Check it here, because the error of the linker
        # does not say what to do.
        include(CheckCXXSourceCompiles)
        set(CMAKE_REQUIRED_FLAGS -fopenmp)
        set(CMAKE_REQUIRED_LINK_OPTIONS -static)
        check_cxx_source_compiles(
            "#include <omp.h>\nint main(){ return omp_get_max_threads() > 0 ? 0 : 1; }"
            GFO_HAS_STATIC_OPENMP
        )
        unset(CMAKE_REQUIRED_FLAGS)
        unset(CMAKE_REQUIRED_LINK_OPTIONS)
        if(NOT GFO_HAS_STATIC_OPENMP)
            # Look again next time, when the package may be installed.
            unset(GFO_HAS_STATIC_OPENMP CACHE)
            message(FATAL_ERROR
                "The compiler has no static OpenMP library, which gfo uses for threads.\n"
                "With MSYS2, install it with: pacman -S mingw-w64-ucrt-x86_64-libgomp\n"
                "To build without threads, set GFO_OPENMP=OFF. With pip:\n"
                "    pip install . -C cmake.define.GFO_OPENMP=OFF"
            )
        endif()
    else()
        if(MSVC)
            # The default OpenMP version of MSVC only allows signed loop counters.
            set(OpenMP_RUNTIME_MSVC llvm)
        endif()
        if(APPLE AND NOT OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
            # Apple's compiler comes without OpenMP. Homebrew installs it outside of the folders
            # that CMake searches. Without Homebrew this has no effect.
            execute_process(
                COMMAND brew --prefix libomp
                OUTPUT_VARIABLE OpenMP_ROOT
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )
        endif()
        find_package(OpenMP COMPONENTS CXX)
        if(NOT OpenMP_CXX_FOUND)
            message(FATAL_ERROR
                "The compiler has no OpenMP, which gfo uses for threads.\n"
                "On macOS, install it with: brew install libomp\n"
                "To build without threads, set GFO_OPENMP=OFF. With pip:\n"
                "    pip install . -C cmake.define.GFO_OPENMP=OFF"
            )
        endif()
        target_link_libraries(gfo_engine PUBLIC OpenMP::OpenMP_CXX)
    endif()
elseif(NOT MSVC)
    # The compiler then ignores "#pragma omp", and the variables that are only used there.
    target_compile_options(gfo_engine PUBLIC -Wno-unknown-pragmas -Wno-unused-variable)
endif()

# PYTHON EXTENSION

if(GFO_BUILD_PYTHON)
    # Uses the Python that runs the build.
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 3.0 CONFIG REQUIRED)

    # NO_EXTRAS: without the link-time optimization that pybind11 would add. Like this, the
    # extension and the example contain the same machine code.
    pybind11_add_module(_pso MODULE NO_EXTRAS src/pso/pso_bindings.cpp)
    target_link_libraries(_pso PRIVATE gfo_engine)

    if(GFO_IN_PLACE)
        # The generator expression $<1:> is empty. It keeps Visual Studio and Xcode from adding a
        # subfolder like Release/.
        set_target_properties(_pso PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src/gfo$<1:>"
        )
    else()
        install(TARGETS _pso LIBRARY DESTINATION gfo)
    endif()
endif()

# C++ EXAMPLE

if(GFO_BUILD_EXAMPLE)
    add_executable(gfo_example examples/cpp_example.cpp)
    target_link_libraries(gfo_example PRIVATE gfo_engine)
    # tests/test_cpp_example.py looks for the program here.
    set_target_properties(gfo_example PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/build$<1:>"
    )
endif()
