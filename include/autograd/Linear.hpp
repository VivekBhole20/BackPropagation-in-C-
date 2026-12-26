#pragma once

#include <stdexcept>
#include <random>
#include <cmath>

#include "Ops.hpp"

namespace microtorch::autograd
{
    template <typename T>
    class Linear{
        Tensor<T> W,b;

    public:
        Linear(size_t in_features,size_t out_features)
        : W(out_features,in_features),
        b(out_features,1)
        {
            if (in_features == 0 || out_features == 0)
            {
                throw std::invalid_argument(
                    "Linear: feature dimensions must be non-zero");
            }

            static std::default_random_engine generator(42);
            double bound=std::sqrt(6.0/static_cast<double>(in_features+out_features));

            std::uniform_real_distribution<double> distribution(-bound,bound);

            for(size_t i=0;i<out_features;i++)
            {
                for(size_t j=0;j<in_features;j++)
                {
                    W.data()(i,j)=static_cast<T>(distribution(generator));
                }

                b.data()(i,0)=static_cast<T>(distribution(generator));
            }
        }

        Tensor<T>& weight() { return this->W; }

        Tensor<T>& bias() { return this->b; }

        Tensor<T> forward(const Tensor<T> &X) const
        {
            return matmul(W,X) + b;
        }
    };
}