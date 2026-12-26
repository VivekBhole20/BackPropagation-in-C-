#pragma once

#include <vector>
#include <stdexcept>
#include <random>
#include <cmath>
#include <type_traits>
#include "Matrix.hpp"

namespace microtorch::manual
{
    template <typename T>
    class Linear{
        Matrix<T> W,b;
        
        // accumulating grads buffers only reset with zero_grad
        Matrix<T> W_grad,b_grad;

        // pointer to input , cahced for backward run
        // const Matrix<T> *input_ptr=nullptr;
        
        // cache/temporary buffers to avoid frequent heap allocations
        Matrix<T> m_input_T,m_W_T,m_b_grad,m_W_grad;

        bool has_cache=false;

        public:
        Linear(size_t in_features,size_t out_features)
        : W(out_features,in_features),
        b(out_features,1),
        W_grad(out_features,in_features),
        b_grad(out_features,1)
        {
            static std::default_random_engine generator(42);
            double bound=std::sqrt(6.0/static_cast<double>(in_features+out_features));
            
            // using DistributionType=std::conditional_t<
            //     std::is_integral_v<T>,
            //     std::uniform_int_distribution<T>,
            //     std::uniform_real_distribution<T>
            // >;

            std::uniform_real_distribution<double> distribution(-bound,bound);

            for(size_t i=0;i<out_features;i++)
            {
                for(size_t j=0;j<in_features;j++)
                {
                    W(i,j)=static_cast<T>(distribution(generator));
                }

                b(i,0)=static_cast<T>(distribution(generator));
            }
        }

        Matrix<T>& get_W() { return this->W; }
        Matrix<T>& get_Wgrad() { return this->W_grad; }

        Matrix<T>& get_b() { return this->b; }
        Matrix<T>& get_bgrad() { return this->b_grad; }
        
        // input(in_features,batch_size) -> output(out_features,batch_size)
        void forward_out(const Matrix<T> &input,Matrix<T> &Z_out)
        {
            if(input.rows()!=W.cols())
            {
                throw std::invalid_argument("Incompatible matrix dimensions for linear layer");
            }
            
            // this->input_ptr=&input;
            input.transpose_out(this->m_input_T); //calculate and store transpose of input before so no need to store the input itself.
            this->has_cache=true;

            this->W.matrix_multiplication_out(input,Z_out);
            Z_out.binary_map_in_place(this->b,[](T e1,T e2){ return e1+e2; });
        }

        void zero_grad()
        {
            W_grad.fill(static_cast<T>(0.0));
            b_grad.fill(static_cast<T>(0.0));
        }

        // dZ(out_features,batch_size) -> dA_prev(in_features,batch_size)
        void backward_out(const Matrix<T> &dZ_in,Matrix<T> &dA_prev_out)
        {
            if (!this->has_cache)
            {
                throw std::runtime_error("backward_out called before forward_out!");
            }
            if (dZ_in.rows() != W.rows())
            {
                throw std::invalid_argument("Linear::backward_out: dZ rows must match W.rows()");
            }

            dZ_in.reduce_dim1_out(static_cast<T>(0.0),this->m_b_grad,[](T result,T e){ return result+e; });
            // DEBUG("Hi before W")
            // this->input.transpose_out(this->m_input_T);
            dZ_in.matrix_multiplication_out(this->m_input_T,this->m_W_grad);
            // DEBUG("Hi before dA");
            this->W_grad.binary_map_in_place(this->m_W_grad,[](T e1,T e2){ return e1+e2; });
            this->b_grad.binary_map_in_place(this->m_b_grad,[](T e1,T e2){ return e1+e2; });
            
            this->W.transpose_out(this->m_W_T);
            this->m_W_T.matrix_multiplication_out(dZ_in,dA_prev_out);

            this->has_cache=false;
        }
    };
}