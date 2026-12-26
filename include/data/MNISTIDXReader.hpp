#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Matrix.hpp"

namespace microtorch::data
{
    inline std::uint32_t read_idx_u32(std::ifstream& file)
    {
        unsigned char bytes[4];
        if (!file.read(reinterpret_cast<char*>(bytes), 4))
            throw std::runtime_error("Truncated MNIST IDX header");

        return (static_cast<std::uint32_t>(bytes[0]) << 24) |
               (static_cast<std::uint32_t>(bytes[1]) << 16) |
               (static_cast<std::uint32_t>(bytes[2]) << 8) |
                static_cast<std::uint32_t>(bytes[3]);
    }

    template <typename T>
    std::pair<Matrix<T>, Matrix<T>> load_mnist_idx(
        const std::string& images_path,
        const std::string& labels_path)
    {
        std::ifstream images_file(images_path, std::ios::binary);
        if (!images_file)
            throw std::runtime_error("Could not open MNIST image file: " + images_path);

        if (read_idx_u32(images_file) != 2051)
            throw std::runtime_error("Invalid MNIST image file magic number");

        const std::size_t count = read_idx_u32(images_file);
        const std::size_t rows = read_idx_u32(images_file);
        const std::size_t cols = read_idx_u32(images_file);

        const std::size_t max_size = std::numeric_limits<std::size_t>::max();
        if (count == 0 || rows == 0 || cols == 0 || rows > max_size / cols)
            throw std::runtime_error("Invalid MNIST image dimensions or count");

        const std::size_t pixels_per_image = rows * cols;
        if (count > max_size / pixels_per_image ||
            pixels_per_image > static_cast<std::size_t>(
                std::numeric_limits<std::streamsize>::max()))
            throw std::runtime_error("MNIST image data is too large");

        Matrix<T> inputs(pixels_per_image, count);
        std::vector<unsigned char> image(pixels_per_image);

        for (std::size_t sample = 0; sample < count; ++sample)
        {
            if (!images_file.read(
                    reinterpret_cast<char*>(image.data()),
                    static_cast<std::streamsize>(pixels_per_image)))
                throw std::runtime_error("Truncated MNIST image data");

            for (std::size_t pixel = 0; pixel < pixels_per_image; ++pixel)
                inputs(pixel, sample) =
                    static_cast<T>(image[pixel]) / static_cast<T>(255);
        }

        std::ifstream labels_file(labels_path, std::ios::binary);
        if (!labels_file)
            throw std::runtime_error("Could not open MNIST label file: " + labels_path);

        if (read_idx_u32(labels_file) != 2049)
            throw std::runtime_error("Invalid MNIST label file magic number");

        if (read_idx_u32(labels_file) != count)
            throw std::runtime_error("MNIST image and label counts do not match");

        Matrix<T> targets(10, count, static_cast<T>(0));

        for (std::size_t sample = 0; sample < count; ++sample)
        {
            unsigned char label;
            if (!labels_file.read(reinterpret_cast<char*>(&label), 1))
                throw std::runtime_error("Truncated MNIST label data");

            if (label >= 10)
                throw std::runtime_error("MNIST label is outside the range 0-9");

            targets(label, sample) = static_cast<T>(1);
        }

        return {std::move(inputs), std::move(targets)};
    }
}