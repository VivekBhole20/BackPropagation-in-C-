#pragma once

#include "Matrix.hpp"

template<typename T>
class MSELoss{
    Matrix<T> predictions_cache,target_cache;

    public:
    T forward(const Matrix<T> &predictions,const Matrix<T> &target)
    {
        if(predictions.rows()!=target.rows() || predictions.cols()!=target.cols())
        {
            throw std::invalid_argument("Incompatible matrix dimensions for calculating MSE Loss");
        }

        this->predictions_cache=predictions;
        this->target_cache=target;

        size_t m=predictions.rows(),n=predictions.cols();

        T loss=predictions.binary_map(target,[](T e1,T e2) { return e1-e2; } ).map([](T e) { return e*e; } ).sum();

        size_t elements=m*n;

        return (loss)/(static_cast<T>(2.0)*static_cast<T>(elements));
    }

    Matrix<T> backward()
    {   
        // to be replaced after wards for a matrix operation
        size_t m=this->predictions_cache.rows(),n=this->predictions_cache.cols();

        T elements=static_cast<T>(m*n);

        Matrix<T> dA=this->predictions_cache.binary_map(this->target_cache,[elements](T e1,T e2) { return (e1-e2)/(elements); });

        return dA;
    }
};