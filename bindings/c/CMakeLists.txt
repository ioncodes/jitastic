cmake_minimum_required(VERSION 3.24)
project(jitastic_c LANGUAGES C)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreadedDLL)

set(JITASTIC_CARGO_PROFILE release CACHE STRING "Cargo profile used to build the jitastic library")
option(JITASTIC_C_EXAMPLES "Build the jitastic C examples" ON)

find_program(CARGO cargo REQUIRED)
cmake_path(ABSOLUTE_PATH CMAKE_CURRENT_LIST_DIR OUTPUT_VARIABLE JITASTIC_C_DIR)
cmake_path(GET JITASTIC_C_DIR PARENT_PATH JITASTIC_BINDINGS_DIR)
cmake_path(GET JITASTIC_BINDINGS_DIR PARENT_PATH JITASTIC_ROOT)

if(JITASTIC_CARGO_PROFILE STREQUAL "dev")
    set(JITASTIC_PROFILE_DIR debug)
else()
    set(JITASTIC_PROFILE_DIR ${JITASTIC_CARGO_PROFILE})
endif()

if(MSVC)
    set(JITASTIC_LIBRARY_NAME jitastic.lib)
else()
    set(JITASTIC_LIBRARY_NAME libjitastic.a)
endif()

set(JITASTIC_LIBRARY "${JITASTIC_ROOT}/target/${JITASTIC_PROFILE_DIR}/${JITASTIC_LIBRARY_NAME}")

add_custom_target(jitastic_cargo
    COMMAND "${CARGO}" build -p jitastic-ffi --profile ${JITASTIC_CARGO_PROFILE}
    WORKING_DIRECTORY "${JITASTIC_ROOT}"
    BYPRODUCTS "${JITASTIC_LIBRARY}"
    COMMENT "Building jitastic with cargo"
    USES_TERMINAL
)

add_library(jitastic_c STATIC IMPORTED GLOBAL)
set_target_properties(jitastic_c PROPERTIES
    IMPORTED_LOCATION "${JITASTIC_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${JITASTIC_C_DIR}/include"
)
add_dependencies(jitastic_c jitastic_cargo)

if(WIN32)
    target_link_libraries(jitastic_c INTERFACE kernel32 ntdll userenv ws2_32 dbghelp synchronization)
elseif(APPLE)
    target_link_libraries(jitastic_c INTERFACE System m)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(jitastic_c INTERFACE Threads::Threads ${CMAKE_DL_LIBS} m)
endif()

add_library(jitastic::c ALIAS jitastic_c)

if(JITASTIC_C_EXAMPLES)
    foreach(example fibonacci brainfuck)
        add_executable(${example}_c examples/${example}.c)
        target_link_libraries(${example}_c PRIVATE jitastic::c)

        if(MSVC)
            target_compile_options(${example}_c PRIVATE /W4 /permissive- /Zi)
            target_link_options(${example}_c PRIVATE /DEBUG /OPT:REF /OPT:ICF)
        else()
            target_compile_options(${example}_c PRIVATE -Wall -Wextra -Wpedantic)
        endif()
    endforeach()
endif()
