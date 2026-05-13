#pragma once

#include <fstream>
#include <string>
#include "grid.h"

void savePPM(const Grid& grid, const std::string& filename) {

    std::ofstream file(filename);

    file << "P3\n";
    file << grid.width << " " << grid.height << "\n";
    file << "255\n";

    for (int y = 0; y < grid.height; y++) {
        for (int x = 0; x < grid.width; x++) {

            Pixel p = grid.at(x, y);

            int r = static_cast<int>(p.r);
            int g = static_cast<int>(p.g);
            int b = static_cast<int>(p.b);

            if (r < 0) r = 0;
            if (g < 0) g = 0;
            if (b < 0) b = 0;

            if (r > 255) r = 255;
            if (g > 255) g = 255;
            if (b > 255) b = 255;

            file << r << " "
                << g << " "
                << b << " ";
        }

        file << "\n";
    }

    file.close();
}