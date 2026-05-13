#include <mpi.h>

#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>

#include "../common/grid.h"
#include "../common/pixel.h"
#include "../common/ppm_writer.h"

constexpr int ITERATIONS = 1000;
constexpr float SOURCE_POWER = 255.0f;

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int worldRank;
    int worldSize;

    MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    std::vector<int> gridSizes = { 256, 512, 1024 };

    if (worldRank == 0)
    {
        std::cout << "===== MPI =====\n";
        std::cout << "Iterations: " << ITERATIONS << "\n";
        std::cout << "Processes: " << worldSize << "\n\n";
    }

    for (int size : gridSizes)
    {
        if (size % worldSize != 0)
        {
            if (worldRank == 0)
            {
                std::cout << "Grid: " << size << "x" << size
                    << " skipped because height is not divisible by process count\n";
            }

            continue;
        }

        const int rowsPerProcess = size / worldSize;

        Grid localGrid(size, rowsPerProcess + 2);
        Grid newGrid(size, rowsPerProcess + 2);

        int globalStartY = worldRank * rowsPerProcess;
        int centerY = size / 2;

        if (centerY >= globalStartY &&
            centerY < globalStartY + rowsPerProcess)
        {
            int localY = centerY - globalStartY + 1;

            localGrid.at(size / 4, localY) =
            { SOURCE_POWER, 0, 0 };

            localGrid.at(size / 2, localY) =
            { 0, SOURCE_POWER, 0 };

            localGrid.at(3 * size / 4, localY) =
            { 0, 0, SOURCE_POWER };
        }

        MPI_Barrier(MPI_COMM_WORLD);

        auto start =
            std::chrono::high_resolution_clock::now();

        for (int iter = 0; iter < ITERATIONS; iter++)
        {
            MPI_Status status;

            // upper halo
            if (worldRank > 0)
            {
                MPI_Sendrecv(
                    &localGrid.data[1 * size],
                    size * sizeof(Pixel),
                    MPI_BYTE,
                    worldRank - 1,
                    0,

                    &localGrid.data[0 * size],
                    size * sizeof(Pixel),
                    MPI_BYTE,
                    worldRank - 1,
                    1,

                    MPI_COMM_WORLD,
                    &status
                );
            }

            // lower halo
            if (worldRank < worldSize - 1)
            {
                MPI_Sendrecv(
                    &localGrid.data[rowsPerProcess * size],
                    size * sizeof(Pixel),
                    MPI_BYTE,
                    worldRank + 1,
                    1,

                    &localGrid.data[(rowsPerProcess + 1) * size],
                    size * sizeof(Pixel),
                    MPI_BYTE,
                    worldRank + 1,
                    0,

                    MPI_COMM_WORLD,
                    &status
                );
            }

            for (int y = 1; y <= rowsPerProcess; y++)
            {
                int globalY = globalStartY + y - 1;

                if (globalY == 0 || globalY == size - 1)
                {
                    continue;
                }

                for (int x = 1; x < size - 1; x++)
                {
                    Pixel center = localGrid.at(x, y);

                    Pixel left = localGrid.at(x - 1, y);
                    Pixel right = localGrid.at(x + 1, y);

                    Pixel up = localGrid.at(x, y - 1);
                    Pixel down = localGrid.at(x, y + 1);

                    Pixel result;

                    result.r =
                        (center.r + left.r + right.r + up.r + down.r) / 5.0f;

                    result.g =
                        (center.g + left.g + right.g + up.g + down.g) / 5.0f;

                    result.b =
                        (center.b + left.b + right.b + up.b + down.b) / 5.0f;

                    newGrid.at(x, y) = result;
                }
            }

            std::swap(localGrid.data, newGrid.data);

            // restore sources
            if (centerY >= globalStartY &&
                centerY < globalStartY + rowsPerProcess)
            {
                int localY = centerY - globalStartY + 1;

                localGrid.at(size / 4, localY) =
                { SOURCE_POWER, 0, 0 };

                localGrid.at(size / 2, localY) =
                { 0, SOURCE_POWER, 0 };

                localGrid.at(3 * size / 4, localY) =
                { 0, 0, SOURCE_POWER };
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);

        auto end =
            std::chrono::high_resolution_clock::now();

        double localElapsed =
            std::chrono::duration<double>(
                end - start).count();

        double elapsed = 0.0;

        MPI_Reduce(
            &localElapsed,
            &elapsed,
            1,
            MPI_DOUBLE,
            MPI_MAX,
            0,
            MPI_COMM_WORLD
        );

        std::vector<Pixel> gathered;

        if (worldRank == 0)
        {
            gathered.resize(size * size);
        }

        MPI_Gather(
            &localGrid.data[1 * size],
            rowsPerProcess * size * sizeof(Pixel),
            MPI_BYTE,

            worldRank == 0 ? gathered.data() : nullptr,
            rowsPerProcess * size * sizeof(Pixel),
            MPI_BYTE,

            0,
            MPI_COMM_WORLD
        );

        if (worldRank == 0)
        {
            std::filesystem::create_directory("results");

            Grid finalGrid(size, size);
            finalGrid.data = gathered;

            savePPM(
                finalGrid,
                "results/mpi_" + std::to_string(size) + ".ppm"
            );

            std::cout << "Grid: " << size << "x" << size
                << " | Time: " << elapsed << " s"
                << " | Output: results/mpi_" << size << ".ppm\n";
        }
    }

    MPI_Finalize();

    return 0;
}
