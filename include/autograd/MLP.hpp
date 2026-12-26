#pragma once

#include <vector>

#include "Ops.hpp"
#include "Linear.hpp"

namespace microtorch::autograd
{
    template <typename T>
    class MLP{
        Linear<T> fc1;
        Linear<T> fc2;
    public:
        MLP(size_t input_features,size_t hidden_features,size_t output_features) : fc1(input_features,hidden_features),fc2(hidden_features,output_features) {}

        Tensor<T> forward(const Tensor<T> &input)
        {
            Tensor<T> act1=Relu(fc1.forward(input));
            return fc2.forward(act1);
        }

        std::vector<Tensor<T>> parameters()
        {
            return {
                fc1.weight(),fc1.bias(),fc2.weight(),fc2.bias()
            };
        }
    };
}