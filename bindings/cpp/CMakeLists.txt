cmake_minimum_required(VERSION 3.24)
project(jitastic_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreadedDLL)

option(JITASTIC_CPP_EXAMPLES "Build the jitastic C++ examples" ON)

if(NOT TARGET jitastic::c)
    set(JITASTIC_C_EXAMPLES OFF CACHE BOOL "Build the jitastic C examples")
    add_subdirectory(../c ${CMAKE_CURRENT_BINARY_DIR}/jitastic_c)
endif()

add_library(jitastic_cpp INTERFACE)
target_include_directories(jitastic_cpp INTERFACE "${CMAKE_CURRENT_LIST_DIR}/include")
target_link_libraries(jitastic_cpp INTERFACE jitastic::c)
target_compile_features(jitastic_cpp INTERFACE cxx_std_23)
add_library(jitastic::cpp ALIAS jitastic_cpp)

if(JITASTIC_CPP_EXAMPLES)
    foreach(example fibonacci brainfuck)
        add_executable(${example}_cpp examples/${example}.cpp)
        target_link_libraries(${example}_cpp PRIVATE jitastic::cpp)

        if(MSVC)
            target_compile_options(${example}_cpp PRIVATE /W4 /permissive- /utf-8 /Zi)
            target_link_options(${example}_cpp PRIVATE /DEBUG /OPT:REF /OPT:ICF)
        else()
            target_compile_options(${example}_cpp PRIVATE -Wall -Wextra -Wpedantic)
        endif()
    endforeach()
endif()
