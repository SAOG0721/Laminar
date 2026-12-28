cmake_minimum_required(VERSION 3.20)
project(laminar_minimal_d3d11 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Pass -DCMAKE_PREFIX_PATH=<path-to-extracted-laminar-sdk-v0.5.0-win64>
find_package(Laminar 0.5.0 REQUIRED)

add_executable(minimal_d3d11 main.cpp)
target_link_libraries(minimal_d3d11 PRIVATE Laminar::laminar)

if(MSVC)
    target_compile_options(minimal_d3d11 PRIVATE /W4 /permissive-)
endif()

# Copy laminar.dll next to the built executable so it runs out of the box.
add_custom_command(TARGET minimal_d3d11 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:Laminar::laminar>"
        "$<TARGET_FILE_DIR:minimal_d3d11>"
    COMMENT "Copying laminar.dll to output directory"
)
