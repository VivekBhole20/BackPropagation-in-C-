#include <algorithm>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <utility>

#include "data/Dataset.hpp"
#include "data/Dataloader.hpp"
#include "data/MNISTIDXReader.hpp"

using namespace microtorch::data;

void check(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

int main()
{
    try
    {
        auto matrices = load_mnist_idx<float>("data\\mnist\\train-images-idx3-ubyte\\train-images.idx3-ubyte","data\\mnist\\train-labels-idx1-ubyte\\train-labels.idx1-ubyte");

        check(matrices.first.rows() == 784, "Expected 784 input features");
        check(matrices.first.cols() == 60000, "Expected 60000 training images");
        check(matrices.second.rows() == 10, "Expected 10 target classes");
        check(matrices.second.cols() == 60000, "Expected 60000 labels");

        for (std::size_t sample = 0; sample < matrices.first.cols(); ++sample)
        {
            float target_sum = 0.0f;
            for (std::size_t row = 0; row < matrices.second.rows(); ++row)
                target_sum += matrices.second(row, sample);

            check(target_sum == 1.0f, "Target column is not one-hot");

            for (std::size_t pixel = 0; pixel < matrices.first.rows(); ++pixel)
            {
                const float value = matrices.first(pixel, sample);
                check(value >= 0.0f && value <= 1.0f,
                      "Pixel value is outside [0, 1]");
            }
        }

        Dataset<float> dataset(
            std::move(matrices.first),
            std::move(matrices.second));

        Dataloader<float> loader(dataset, 64, false);
        Batch<float> batch;

        std::size_t samples_seen = 0;
        std::size_t batches_seen = 0;
        std::size_t last_batch_size = 0;

        while (loader.next(batch))
        {
            const std::size_t expected_count =
                std::min<std::size_t>(64, dataset.size() - samples_seen);

            check(batch.inputs.rows() == 784, "Wrong batch input row count");
            check(batch.inputs.cols() == expected_count, "Wrong batch input column count");
            check(batch.targets.rows() == 10, "Wrong batch target row count");
            check(batch.targets.cols() == expected_count, "Wrong batch target column count");

            // With shuffle disabled, each batch should match consecutive dataset columns.
            for (std::size_t column = 0; column < expected_count; ++column)
            {
                const std::size_t source_sample = samples_seen + column;

                for (std::size_t row = 0; row < 784; ++row)
                    check(batch.inputs(row, column) ==
                              dataset.inputs()(row, source_sample),
                          "Batch input does not match the dataset");

                for (std::size_t row = 0; row < 10; ++row)
                    check(batch.targets(row, column) ==
                              dataset.targets()(row, source_sample),
                          "Batch target does not match the dataset");
            }

            samples_seen += expected_count;
            last_batch_size = expected_count;
            ++batches_seen;
        }

        check(samples_seen == 60000, "Loader did not return every sample");
        check(batches_seen == 938, "Unexpected number of batches");
        check(last_batch_size == 32, "Unexpected final batch size");
        check(!loader.next(batch), "Loader should be exhausted");

        std::cout << "MNIST reader, dataset, and dataloader smoke test passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "MNIST data smoke test failed: " << error.what() << '\n';
        return 1;
    }
}