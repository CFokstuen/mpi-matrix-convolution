cmake_minimum_required(VERSION 3.16)
project(mpi_matrix_convolution LANGUAGES C)

# Set C standard (not C++)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Find MPI package
find_package(MPI REQUIRED)

# Main executable - only include .c files, not .h files
add_executable(mpi_convolution
        src/mpi_convolution.c
        src/convolution.c
        src/matrix_utils.c
        src/matrix.c
        src/mpi_utils.c
)

# Link MPI libraries and set include directories
target_link_libraries(mpi_convolution MPI::MPI_C m)
target_include_directories(mpi_convolution PRIVATE src)

# Utility executables (non-MPI)
add_executable(mkRandomMatrix
        src/mkRandomMatrix.c
        src/matrix.c
)

add_executable(getMatrix
        src/getMatrix.c
        src/matrix.c
)