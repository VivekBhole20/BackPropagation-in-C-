#pragma once

#include <vector>
#include <stdexcept>
#include <random>
#include <cmath>
#include <type_traits>
#include "Matrix.hpp"


template <typename T>
class Linear{
    Matrix<T> W,b,W_grad,b_grad,input_cache;

    public:
    Linear(size_t in_features,size_t out_features)
    : W(out_features,in_features),
      b(out_features,1),
      W_grad(out_features,in_features),
      b_grad(out_features,1),
      input_cache(in_features,1)
    {
        static std::default_random_engine generator(42);
        double bound=1.0/sqrt(static_cast<double>(in_features));
        
        using DistributionType=std::conditional_t<
            std::is_integral_v<T>,
            std::uniform_int_distribution<T>,
            std::uniform_real_distribution<T>
        >;

        DistributionType distribution(static_cast<T>(-bound),static_cast<T>(bound));

        for(size_t i=0;i<out_features;i++)
        {
            for(size_t j=0;j<in_features;j++)
            {
                W(i,j)=distribution(generator);
            }

            b(i,0)=distribution(generator);
        }
    }

    Matrix<T>& get_W() { return this->W; }
    Matrix<T>& get_Wgrad() { return this->W_grad; }

    Matrix<T>& get_b() { return this->b; }
    Matrix<T>& get_bgrad() { return this->b_grad; }

    Matrix<T> forward(const Matrix<T> &input)
    {
        if(input.rows()!=W.cols() || input.cols()!=1)
        {
            throw std::invalid_argument("Incompatible matrix dimensions for linear layer");
        }

        this->input_cache=input;

        Matrix<T> Z=(this->W.dot(input).binary_map(this->b,[](T e1,T e2){ return e1+e2; }));

        return Z;
    }

    void zero_grad()
    {
        W_grad.fill(static_cast<T>(0.0));
        b_grad.fill(static_cast<T>(0.0));
    }

    Matrix<T> backward(const Matrix<T> &dZ)
    {
        this->b_grad=dZ;
        // DEBUG("Hi before W")
        this->W_grad=dZ.dot(this->input_cache.transpose());
        // DEBUG("Hi before dA");
        Matrix<T> dA_prev=this->W.transpose().dot(dZ);

        return dA_prev;
    }
};