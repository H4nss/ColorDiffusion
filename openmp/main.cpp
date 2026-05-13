#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <omp.h>

#include "../common/grid.h"
#include "../common/ppm_writer.h"

constexpr int ITERATIONS = 1000;
constexpr float SOURCE_POWER = 255.0f;

double runSimulation(int size, int threads) {

    omp_set_num_threads(threads);

    Grid grid(size, size);
    Grid newGrid(size, size);

    grid.at(size / 4, size / 2) =
    { SOURCE_POWER, 0, 0 };

    grid.at(size / 2, size / 2) =
    { 0, SOURCE_POWER, 0 };

    grid.at(3 * size / 4, size / 2) =
    { 0, 0, SOURCE_POWER };

    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < ITERATIONS; iter++) {

#pragma omp parallel for
        for (int y = 1; y < size - 1; y++) {

            for (int x = 1; x < size - 1; x++) {

                Pixel center = grid.at(x, y);

                Pixel up = grid.at(x, y - 1);
                Pixel down = grid.at(x, y + 1);

                Pixel left = grid.at(x - 1, y);
                Pixel right = grid.at(x + 1, y);

                newGrid.at(x, y).r =
                    (center.r + up.r + down.r + left.r + right.r) / 5.0f;

                newGrid.at(x, y).g =
                    (center.g + up.g + down.g + left.g + right.g) / 5.0f;

                newGrid.at(x, y).b =
                    (center.b + up.b + down.b + left.b + right.b) / 5.0f;
            }
        }

        std::swap(grid, newGrid);

        // restore sources
        grid.at(size / 4, size / 2) =
        { SOURCE_POWER, 0, 0 };

        grid.at(size / 2, size / 2) =
        { 0, SOURCE_POWER, 0 };

        grid.at(3 * size / 4, size / 2) =
        { 0, 0, SOURCE_POWER };
    }

    auto end = std::chrono::high_resolution_clock::now();

    if (threads == 8) {

        std::filesystem::create_directory("results");

        savePPM(
            grid,
            "results/openmp_" + std::to_string(size) + ".ppm"
        );
    }

    return std::chrono::duration<double>(end - start).count();
}

int main() {

    std::vector<int> gridSizes = { 256, 512, 1024 };
    std::vector<int> threadCounts = { 1, 2, 4, 8 };

    std::cout << "===== OpenMP =====\n";
    std::cout << "Iterations: " << ITERATIONS << "\n\n";

    for (int size : gridSizes) {

        std::cout << "Grid: " << size << "x" << size << "\n";

        double sequentialTime = 0.0;

        for (int threads : threadCounts) {

            double time = runSimulation(size, threads);

            if (threads == 1)
                sequentialTime = time;

            double speedup = sequentialTime / time;

            std::cout << "Threads: " << threads
                << " | Time: " << time << " s"
                << " | Speedup: " << speedup << "x\n";
        }

        std::cout << "Output: results/openmp_" << size << ".ppm\n\n";
    }

    return 0;
}
