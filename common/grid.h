#pragma once

#include <vector>
#include "pixel.h"

class Grid {
public:
    int width;
    int height;

    std::vector<Pixel> data;

    Grid(int w, int h)
        : width(w), height(h), data(w* h) {
    }

    Pixel& at(int x, int y) {
        return data[y * width + x];
    }

    const Pixel& at(int x, int y) const {
        return data[y * width + x];
    }
};