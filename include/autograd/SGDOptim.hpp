#pragma once

#include <memory>
#include <utility>
#include <vector>

#include "Matrix.hpp"
#include "Tensor.hpp"

namespace microtorch::autograd
{
    template <typename T>
    class SGDOptim{
        std::vector<Tensor<T>> params;
        T lr;
    public:
        SGDOptim(std::vector<Tensor<T>> parameters,const T learning_rate) : params(std::move(parameters)),lr(learning_rate) {}

        void step()
        {
            for(Tensor<T> &p:params)
            {
                p.data().binary_map_in_place(p.grad(),[this](const T &e1,const T &e2){ return e1-this->lr*e2; });
            }
        }

        void zero_grad()
        {
            for(Tensor<T> &p:params)
            {
                p.grad().fill(static_cast<T>(0));
            }
        }
    };
}