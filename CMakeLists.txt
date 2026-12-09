cmake_minimum_required(VERSION 3.15)
project(MatrixInverse C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

add_executable(MatrixInverse
    main.c
    matrix.c
    numbers.c
)

target_link_libraries(MatrixInverse PRIVATE Threads::Threads m)

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(MatrixInverse PRIVATE -O3 -march=native -Wall -Wextra)
endif()