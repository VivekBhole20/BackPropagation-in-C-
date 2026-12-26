#pragma once

#include <cmath>
#include <stdexcept>
#include "Matrix.hpp"

namespace microtorch::manual
{
    template <typename T>
    class Sigmoid{
        Matrix<T> m_A;
        bool has_cache=false;

        // temporary buffers for intermediate operations to avoid frequency heap allocations.

        public:
        // Z(out_features,batch_size) -> A(out_features,batch_size)
        void forward_out(const Matrix<T> &Z_in,Matrix<T> &A_out)
        {
            Z_in.map_out(A_out,[](T e){ return static_cast<T>(1.0)/(static_cast<T>(1.0)+std::exp(-e)); });

            A_out.map_out(this->m_A,[](T e){ return e; }); // assign A to m_A
            this->has_cache=true;
        }

        // no dimension change dZ same as dA.
        void backward_out(const Matrix<T> &dA_in,Matrix<T> &dZ_out)
        {
            if (!this->has_cache)
            {
                throw std::runtime_error("Sigmoid backward_out called before forward_out!");
            }
            if (dA_in.rows() != m_A.rows() || dA_in.cols() != m_A.cols())
            {
                throw std::invalid_argument("Sigmoid::backward_out: dA_in and cached A must have same shape");
            }
            // DEBUG("Hi before");

            dA_in.binary_map_out(this->m_A,dZ_out,this->m_A.rows(),this->m_A.cols(),[](T e1,T e2){ return e1*(e2*(static_cast<T>(1.0)-e2)); });

            this->has_cache=false;

            // DEBUG("Hi after");
        }

        void zero_grad() 
        {
            // Activations have no parameters/gradients to reset
        }
    };
}