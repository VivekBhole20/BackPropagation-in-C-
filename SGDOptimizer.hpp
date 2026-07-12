#pragma once

#include <vector>
#include "Matrix.hpp"

template <typename T>
class SGDOptimizer{
    T lr;

    std::vector<Matrix<T>*> parameters;
    std::vector<Matrix<T>*> gradients;

    public:
        SGDOptimizer(T learning_rate) : lr(learning_rate) {}

        void registerParams(Matrix<T> &params,Matrix<T> &grads)
        {
            parameters.push_back(&params);
            gradients.push_back(&grads);
        }

        void step()
        {
            T curr_lr=this->lr;

            for(size_t i=0;i<this->parameters.size();i++)
            {
                Matrix<T> &param=(*this->parameters[i]);
                const Matrix<T> &grad=(*this->gradients[i]);

                param.binary_map_in_place(grad,[curr_lr](T p,T g){ return p-curr_lr*g; });  // 1. So when the gradient is negative which means we must move our x value backwards or decrease the x value to increase the y value and when the gradient is positive it means we must move the x value forward or increase the x value to increase the y value.
                // 2. And as we want to decrease the loss we put negative sign and essentially reverse the direction the gradient points to
            }
        }
};