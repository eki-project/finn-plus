# C simulation testbenches of the LSP kernels, built with the host compiler.
#   cmake -S . -B build && cmake --build build && ctest --test-dir build [-R <test>]
cmake_minimum_required(VERSION 3.20)
project(lsp_kernels LANGUAGES CXX)

# C++14 as in Vitis HLS 2024.2
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# compile_commands.json for clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_path(HLS_INCLUDE_DIR ap_int.h HINTS "$ENV{XILINX_HLS}/include" NO_DEFAULT_PATH REQUIRED)
include_directories(common)
include_directories(SYSTEM "${HLS_INCLUDE_DIR}")

# Configurable constants of common/constants.hpp. Each is a cache variable named like its macro:
# left empty, the default from constants.hpp applies; set, it overrides it, e.g.
#   cmake -S . -B build -DLSP_ETHERNET_MTU=9000
# Reset to the default with -DLSP_ETHERNET_MTU=
# A -D on the cmake command line only sets a CMake variable, so the loop passes each set one on to
# the compiler as a macro definition.
set(LSP_CONFIGURABLE_CONSTANTS
    LSP_ETHERNET_MTU
    LSP_RING_WRITE_PIPELINE_DELAY
)
foreach(name IN LISTS LSP_CONFIGURABLE_CONSTANTS)
    set(${name} "" CACHE STRING "Override of ${name} (empty: default from constants.hpp)")
    # Value of the variable whose name is stored in `name`
    set(value "${${name}}")
    if(NOT "${value}" STREQUAL "")
        add_compile_definitions(${name}=${value})
        message(STATUS "${name} = ${value}")
    endif()
endforeach()

# Largest ap_int / ap_uint width of the LSP kernels, passed on as AP_INT_MAX_W. Streams wider than 1024
# bits need more, e.g. -DLSP_AP_INT_MAX_W=4096. Empty: the Vitis HLS default (1024). It is set for the
# targets of this project only, not for anything that includes it.
set(LSP_AP_INT_MAX_W "" CACHE STRING "AP_INT_MAX_W of the LSP kernels (empty: Vitis HLS default, 1024)")
if(NOT "${LSP_AP_INT_MAX_W}" STREQUAL "")
    if(NOT LSP_AP_INT_MAX_W MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "LSP_AP_INT_MAX_W must be a positive integer, not '${LSP_AP_INT_MAX_W}'")
    endif()
    add_compile_definitions(AP_INT_MAX_W=${LSP_AP_INT_MAX_W})
    message(STATUS "LSP_AP_INT_MAX_W = ${LSP_AP_INT_MAX_W}")
endif()

# Storage of the skid buffer FIFO in front of each stream ring output (skid_buffer_t in
# common/helpers.hpp). Only synthesis uses it; C simulation ignores the pragma.
#   0 = HLS chooses (impl=auto, the default)
#   1 = LUTRAM
#   2 = SRL
# e.g. cmake -S . -B build -DLSP_SKID_BUFFER_STORAGE=1
set(LSP_SKID_BUFFER_STORAGE 0 CACHE STRING "Skid buffer FIFO storage: 0 = HLS chooses, 1 = LUTRAM, 2 = SRL")
set(skid_buffer_storage_values 0 1 2)
set_property(CACHE LSP_SKID_BUFFER_STORAGE PROPERTY STRINGS ${skid_buffer_storage_values})
if(NOT LSP_SKID_BUFFER_STORAGE IN_LIST skid_buffer_storage_values)
    message(FATAL_ERROR "LSP_SKID_BUFFER_STORAGE must be 0, 1 or 2, not '${LSP_SKID_BUFFER_STORAGE}'")
endif()
add_compile_definitions(LSP_SKID_BUFFER_STORAGE=${LSP_SKID_BUFFER_STORAGE})
message(STATUS "LSP_SKID_BUFFER_STORAGE = ${LSP_SKID_BUFFER_STORAGE}")

enable_testing()

# C simulation testbench of the components in <file>.hpp of the calling directory, built from
# tb/<file>_tb.cpp. Every further argument is a test, run as `<file>_tb <test>` and named
# <file>.<test>. Exit code 77 marks a test that is not implemented yet.
function(lsp_tb file)
    add_executable(${file}_tb tb/${file}_tb.cpp)
    # The testbenches include the component headers next to the calling CMakeLists.txt
    target_include_directories(${file}_tb PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    foreach(test IN LISTS ARGN)
        add_test(NAME ${file}.${test} COMMAND ${file}_tb ${test})
        set_tests_properties(${file}.${test} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
endfunction()

add_subdirectory(receiver)
add_subdirectory(sender)
# LSP top of one CMAC port, generated from a config (see top/CMakeLists.txt)
add_subdirectory(top)
