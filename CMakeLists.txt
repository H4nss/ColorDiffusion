cmake_minimum_required(VERSION 3.10)

project(ColorDiffusion)

set(CMAKE_CXX_STANDARD 20)

# =========================
# Sequential
# =========================

add_executable(sequential
    sequential/main.cpp
)

# =========================
# OpenMP
# =========================

find_package(OpenMP REQUIRED)

add_executable(openmp_sim
    openmp/main.cpp
)

target_link_libraries(openmp_sim PRIVATE OpenMP::OpenMP_CXX)

# =========================
# MPI
# =========================

find_package(MPI REQUIRED)

add_executable(mpi_sim
    mpi/main.cpp
)

target_include_directories(mpi_sim PRIVATE ${MPI_CXX_INCLUDE_PATH})

target_link_libraries(mpi_sim PRIVATE MPI::MPI_CXX)

enable_language(CUDA)

add_executable(cuda_sim cuda/main.cu)

set_target_properties(cuda_sim PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

target_include_directories(cuda_sim PRIVATE common)