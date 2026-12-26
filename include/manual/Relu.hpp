#pragma once

#include <stdexcept>
#include "Matrix.hpp"

namespace microtorch::manual
{
    template <typename T>
    class Relu{
        Matrix<T> m_A;
        bool has_cache=false;

        public:
            // no dimension change
            void forward_out(const Matrix<T> &Z_in,Matrix<T> &A_out)
            {
                T zero=static_cast<T>(0.0);
                Z_in.map_out(A_out,[zero](T e){ return e>zero?e:zero; });

                A_out.map_out(m_A,[](T e){ return e; });
                this->has_cache=true;
            }

            // no dimension change
            void backward_out(const Matrix<T> &dA_in,Matrix<T> &dZ_out)
            {
                if (!this->has_cache)
                {
                    throw std::runtime_error("Relu backward_out called before forward_out!");
                }
                if (dA_in.rows() != m_A.rows() || dA_in.cols() != m_A.cols())
                {
                    throw std::invalid_argument("Relu::backward_out: dA_in and cached A must have same shape");
                }

                T zero=static_cast<T>(0.0);
                dA_in.binary_map_out(this->m_A,dZ_out,this->m_A.rows(),this->m_A.cols(),[zero](T e1,T e2){ return e2>zero?e1:zero; });

                this->has_cache=false;
            }

            void zero_grad()
            {
                // Activations have no parameters/gradients to reset
            }
    };
}