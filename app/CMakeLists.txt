# project presets
# configure:
#   cmake -S app --preset clang-debug
# symlink:
#   ln -sf build/compile_commands.json app/compile_commands.json
# build (concurrently):
#   cmake --build app/build --parallel 4
# format:
#   cmake --build app/build --target format
# format check:
#   cmake --build app/build --target format-check
# tidy:
#   cmake --build app/build --target tidy

cmake_minimum_required(VERSION 3.25)
project(
    EtudeEngineClient
    VERSION 0.1.0
    DESCRIPTION "A real-time MIDI piano education app."
    LANGUAGES CXX
)

# compiled content location
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

# require c++23 and disable compiler specific flags
set(CMAKE_CXX_STANDARD          23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS        OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# external dependencies
include(FetchContent)

# SDL3
set(SDL_SHARED       ON  CACHE BOOL "" FORCE)
set(SDL_STATIC       OFF CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL3_VER         "release-3.4.22") # current stable on Jan 1

FetchContent_Declare(
    SDL3
    GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
    GIT_TAG ${SDL3_VER}
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(SDL3)

# libremidi
set(LIBREMIDI_HEADER_ONLY OFF CACHE BOOL "" FORCE)
set(LIBREMIDI_VER         "v5.4.3") # current stable on Jan 1

FetchContent_Declare(
    libremidi
    GIT_REPOSITORY https://github.com/celtera/libremidi.git
    GIT_TAG ${LIBREMIDI_VER}
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(libremidi)

# executable
add_library(etude_core STATIC
    src/midi/midi.cpp
    src/render/piano_view.cpp
)

target_include_directories(etude_core
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(etude_core
    PUBLIC SDL3::SDL3 libremidi::libremidi
)

add_executable(etude_engine
    src/main.cpp
)

target_link_libraries(etude_engine
    PRIVATE etude_core
)

# compile flags
if(MSVC)
    target_compile_options(etude_engine PRIVATE
        /W4
        /permissive-
    )
else()
    target_compile_options(etude_engine PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

# developer tools
option(ENABLE_CLANG_FORMAT  "enable clang-format target" OFF)
option(ENABLE_CLANG_TIDY    "enable clang-tidy target" OFF)

include(cmake/format.cmake)
include(cmake/tidy.cmake)