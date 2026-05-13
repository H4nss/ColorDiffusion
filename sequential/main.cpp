#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "../common/grid.h"
#include "../common/ppm_writer.h"

constexpr int ITERATIONS = 1000;
constexpr float SOURCE_POWER = 255.0f;

double runSimulation(int size) {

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

    std::filesystem::create_directory("results");

    savePPM(
        grid,
        "results/sequential_" + std::to_string(size) + ".ppm"
    );

    return std::chrono::duration<double>(end - start).count();
}

int main() {

    std::vector<int> gridSizes = { 256, 512, 1024 };

    std::cout << "===== Sequential =====\n";
    std::cout << "Iterations: " << ITERATIONS << "\n\n";

    for (int size : gridSizes) {

        double time = runSimulation(size);

        std::cout << "Grid: " << size << "x" << size
            << " | Time: " << time << " s"
            << " | Output: results/sequential_" << size << ".ppm\n";
    }

    return 0;
}
