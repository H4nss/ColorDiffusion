#include <cuda_runtime.h>

#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "../common/grid.h"
#include "../common/pixel.h"
#include "../common/ppm_writer.h"

constexpr int ITERATIONS = 1000;
constexpr int BLOCK_SIZE = 16;
constexpr float SOURCE_POWER = 255.0f;

#define CUDA_CHECK(call)                                                     \
    do                                                                       \
    {                                                                        \
        cudaError_t error = (call);                                           \
        if (error != cudaSuccess)                                             \
        {                                                                    \
            std::cerr << "CUDA error: " << cudaGetErrorString(error)          \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";      \
            return 1;                                                        \
        }                                                                    \
    } while (0)

__global__
void diffuseKernelShared(
    Pixel* current,
    Pixel* next,
    int width,
    int height)
{
    __shared__ Pixel tile[BLOCK_SIZE + 2][BLOCK_SIZE + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int x = blockIdx.x * blockDim.x + tx;
    int y = blockIdx.y * blockDim.y + ty;

    int localX = tx + 1;
    int localY = ty + 1;

    if (x < width && y < height)
    {
        tile[localY][localX] =
            current[y * width + x];
    }

    if (tx == 0 && x > 0 && y < height)
    {
        tile[localY][0] =
            current[y * width + (x - 1)];
    }

    if (tx == blockDim.x - 1 &&
        x < width - 1 &&
        y < height)
    {
        tile[localY][localX + 1] =
            current[y * width + (x + 1)];
    }

    if (ty == 0 && y > 0 && x < width)
    {
        tile[0][localX] =
            current[(y - 1) * width + x];
    }

    if (ty == blockDim.y - 1 &&
        y < height - 1 &&
        x < width)
    {
        tile[localY + 1][localX] =
            current[(y + 1) * width + x];
    }

    __syncthreads();

    if (x < width && y < height)
    {
        if (x == 0 || x == width - 1 ||
            y == 0 || y == height - 1)
        {
            next[y * width + x] = current[y * width + x];
        }
        else
        {
            Pixel up    = tile[localY - 1][localX];
            Pixel down  = tile[localY + 1][localX];
            Pixel left  = tile[localY][localX - 1];
            Pixel right = tile[localY][localX + 1];
            Pixel self  = tile[localY][localX];

            Pixel result;

            result.r =
                (up.r + down.r +
                 left.r + right.r +
                 self.r) / 5.0f;

            result.g =
                (up.g + down.g +
                 left.g + right.g +
                 self.g) / 5.0f;

            result.b =
                (up.b + down.b +
                 left.b + right.b +
                 self.b) / 5.0f;

            next[y * width + x] = result;
        }
    }
}

int main()
{
    std::vector<int> gridSizes = { 256, 512, 1024 };

    std::cout << "===== CUDA =====\n";
    std::cout << "Iterations: " << ITERATIONS << "\n";
    std::cout << "Block size: " << BLOCK_SIZE << "x" << BLOCK_SIZE << "\n\n";

    for (int size : gridSizes)
    {
        Grid grid(size, size);

        grid.at(size / 4, size / 2) = { SOURCE_POWER, 0, 0 };
        grid.at(size / 2, size / 2) = { 0, SOURCE_POWER, 0 };
        grid.at(3 * size / 4, size / 2) = { 0, 0, SOURCE_POWER };

        Pixel* d_current;
        Pixel* d_next;

        size_t bytes = size * size * sizeof(Pixel);

        CUDA_CHECK(cudaMalloc(&d_current, bytes));
        CUDA_CHECK(cudaMalloc(&d_next, bytes));

        CUDA_CHECK(cudaMemcpy(
            d_current,
            grid.data.data(),
            bytes,
            cudaMemcpyHostToDevice
        ));

        CUDA_CHECK(cudaMemcpy(
            d_next,
            grid.data.data(),
            bytes,
            cudaMemcpyHostToDevice
        ));

        dim3 threads(BLOCK_SIZE, BLOCK_SIZE);

        dim3 blocks(
            (size + BLOCK_SIZE - 1) / BLOCK_SIZE,
            (size + BLOCK_SIZE - 1) / BLOCK_SIZE
        );

        auto start =
            std::chrono::high_resolution_clock::now();

        for (int i = 0; i < ITERATIONS; ++i)
        {
            diffuseKernelShared<<<blocks, threads>>>(
                d_current,
                d_next,
                size,
                size
            );
            CUDA_CHECK(cudaGetLastError());

            std::swap(d_current, d_next);

            Pixel red   = { SOURCE_POWER, 0, 0 };
            Pixel green = { 0, SOURCE_POWER, 0 };
            Pixel blue  = { 0, 0, SOURCE_POWER };

            CUDA_CHECK(cudaMemcpy(
                d_current + ((size / 2) * size + (size / 4)),
                &red,
                sizeof(Pixel),
                cudaMemcpyHostToDevice
            ));

            CUDA_CHECK(cudaMemcpy(
                d_current + ((size / 2) * size + (size / 2)),
                &green,
                sizeof(Pixel),
                cudaMemcpyHostToDevice
            ));

            CUDA_CHECK(cudaMemcpy(
                d_current + ((size / 2) * size + (3 * size / 4)),
                &blue,
                sizeof(Pixel),
                cudaMemcpyHostToDevice
            ));
        }

        CUDA_CHECK(cudaDeviceSynchronize());

        auto end =
            std::chrono::high_resolution_clock::now();

        CUDA_CHECK(cudaMemcpy(
            grid.data.data(),
            d_current,
            bytes,
            cudaMemcpyDeviceToHost
        ));

        std::filesystem::create_directory("results");

        savePPM(
            grid,
            "results/cuda_" + std::to_string(size) + ".ppm"
        );

        CUDA_CHECK(cudaFree(d_current));
        CUDA_CHECK(cudaFree(d_next));

        double elapsed =
            std::chrono::duration<double>(
                end - start).count();

        std::cout << "Grid: " << size << "x" << size
            << " | Time: " << elapsed << " s"
            << " | Output: results/cuda_" << size << ".ppm\n";
    }

    return 0;
}
