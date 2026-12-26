#include <iostream>
#include <chrono>
#include <random>

#include "Matrix.hpp"
#include "manual/Linear.hpp"
#include "manual/Relu.hpp"
#include "manual/SoftmaxCrossEntropyLoss.hpp"
#include "manual/SGDOptimizer.hpp"

int main() {
    using microtorch::Matrix;
    using namespace microtorch::manual;

    using T = float;

    // Hyperparameters
    const size_t in_features = 784; // e.g. 28x28 images
    const size_t hidden_features = 128;
    const size_t num_classes = 10;
    const size_t batch_size = 512;
    const size_t num_batches = 50;  // 3,200 samples total per epoch
    const size_t epochs = 100;
    const T learning_rate = 0.15;
    

    std::cout << "--- Initializing 2-Layer Network (784 -> 128 -> 10) ---" << std::endl;
    std::cout << "Batch size: " << batch_size << " | Batches/Epoch: " << num_batches << std::endl;

    // Instantiate layers
    Linear<T> fc1(in_features, hidden_features);
    Relu<T> relu1;
    Linear<T> fc2(hidden_features, num_classes);
    SoftmaxCrossEntropyLoss<T> criterion;

    // Optimizer setup
    SGDOptimizer<T> optimizer(learning_rate);
    optimizer.registerParams(fc1.get_W(), fc1.get_Wgrad());
    optimizer.registerParams(fc1.get_b(), fc1.get_bgrad());
    optimizer.registerParams(fc2.get_W(), fc2.get_Wgrad());
    optimizer.registerParams(fc2.get_b(), fc2.get_bgrad());

    // Generate synthetic dummy dataset: Inputs (784, batch_size) & One-hot Targets (10, batch_size)
    std::vector<Matrix<T>> X_batches;
    std::vector<Matrix<T>> Y_batches;
    std::default_random_engine rng(1337);
    std::uniform_real_distribution<T> dist(0.0, 1.0);

    for (size_t b = 0; b < num_batches; ++b) {
        Matrix<T> X(in_features, batch_size);
        Matrix<T> Y(num_classes, batch_size, static_cast<T>(0.0));

        for (size_t i = 0; i < in_features; ++i) {
            for (size_t j = 0; j < batch_size; ++j) {
                X(i, j) = dist(rng);
            }
        }
        for (size_t j = 0; j < batch_size; ++j) {
            size_t label = j % num_classes;
            Y(label, j) = static_cast<T>(1.0); // One-hot target
        }
        X_batches.push_back(X);
        Y_batches.push_back(Y);
    }

    std::cout << "Starting benchmark timing over " << epochs << " epochs..." << std::endl;

    auto start_time = std::chrono::high_resolution_clock::now();

    Matrix<T> z1,a1,logits,dLogits,dA1,dZ1,dA0;
    for (size_t epoch = 1; epoch <= epochs; ++epoch) {
        T epoch_loss = static_cast<T>(0.0);

        for (size_t b = 0; b < num_batches; ++b) {
            
            
            // Forward Pass
            fc1.forward_out(X_batches[b],z1);
            relu1.forward_out(z1,a1);
            fc2.forward_out(a1,logits);
            
            T loss = criterion.forward(logits, Y_batches[b]);
            epoch_loss += loss;
            
            // Intialize grads to zero
            fc1.zero_grad();
            fc2.zero_grad();

            // Backward Pass
            criterion.backward_out(dLogits);
            fc2.backward_out(dLogits,dA1);
            relu1.backward_out(dA1,dZ1);
            fc1.backward_out(dZ1,dA0); // dA0 here is dummy because we cant reuse any other buffers as all have different sizes.

            // Parameter Update
            optimizer.step();
        }

        if (epoch % 20 == 0 || epoch == 1) {
            std::cout << "Epoch " << epoch << "/" << epochs 
                      << " | Avg Loss: " << (epoch_loss / num_batches) << std::endl;
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end_time - start_time;

    std::cout << "----------------------------------------" << std::endl;
    std::cout << "Benchmark Finished in: " << duration.count() << " ms" << std::endl;

    return 0;
}