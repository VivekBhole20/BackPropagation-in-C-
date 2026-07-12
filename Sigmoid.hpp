#pragma once

#include <cmath>
#include "Matrix.hpp"

template <typename T>
class Sigmoid{
    Matrix<T> A_cache;

    public:
    Matrix<T> forward(const Matrix<T> &Z)
    {
        Matrix<T> A=Z.map([](T e) { return static_cast<T>(1.0)/(static_cast<T>(1.0)+std::exp(-e)); });

        this->A_cache=A;

        return A;
    }

    Matrix<T> backward(const Matrix<T> &dA)
    {
        Matrix<T> slopes=this->A_cache.map([](T e) { return e*(static_cast<T>(1.0)-e); });

        // DEBUG("Hi before");

        Matrix<T> dZ=dA.binary_map(slopes,[](T e1,T e2){ return e1*e2; });

        // DEBUG("Hi after");

        return dZ;
    }
};