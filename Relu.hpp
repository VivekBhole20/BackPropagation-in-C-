#pragma once

#include "Matrix.hpp"

template <typename T>
class Relu{
    Matrix<T> A_cache;

    public:
        Matrix<T> forward(const Matrix<T> &Z)
        {
            Matrix<T> A=Z.map([](T e){ return e>static_cast<T>(0.0)?e:static_cast<T>(0.0); });

            this->A_cache=A;

            return A;
        }

        Matrix<T> backward(const Matrix<T> &dA)
        {
            Matrix<T> slopes=this->A_cache.map([](T e){ return e>static_cast<T>(0.0)?static_cast<T>(1.0):static_cast<T>(0.0); });

            return dA.binary_map(slopes,[](T e1,T e2){ return e1*e2; });
        }
};