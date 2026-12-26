#pragma once

#include <vector>
#include "Matrix.hpp"
#include "Linear.hpp"

namespace microtorch::manual
{
    template <typename T>
    class SGDOptimizer{
        T lr;

        std::vector<Matrix<T>*> parameters;
        std::vector<const Matrix<T>*> gradients;

        public:
            SGDOptimizer(const T learning_rate) : lr(learning_rate) {}

            void set_learning_rate(T new_lr) { this->lr = new_lr; }
            T get_learning_rate() const { return this->lr; }

            void registerParams(Matrix<T> &params,const Matrix<T> &grads)
            {
                if (params.rows() != grads.rows() || params.cols() != grads.cols())
                {
                    throw std::invalid_argument("SGDOptimizer::registerParams: param and grad shapes must match");
                }
                
                this->parameters.push_back(&params);
                this->gradients.push_back(&grads);
            }

            void registerParams(Linear<T> &layer)
            {
                this->registerParams(layer.get_W(), layer.get_Wgrad());
                this->registerParams(layer.get_b(), layer.get_bgrad());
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
}