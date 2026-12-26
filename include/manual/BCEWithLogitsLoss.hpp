#pragma once

#include <cmath>
#include <algorithm>
#include <type_traits>
#include <stdexcept>
#include "Matrix.hpp"

namespace microtorch::manual
{
    template <typename T>
    class BCEWithLogitsLoss{
        // temporary buffers for intermediate operations to avoid frequency heap allocations.
        Matrix<T> m_predictions,m_loss_matrix,m_targets;
        bool has_cache=false;

        public:
            // logits(1,batch_size),targets(1,batch_size) -> loss(1,1)
            T forward(const Matrix<T> &logits,const Matrix<T> &targets)
            {
                if (logits.rows() != targets.rows() || logits.cols() != targets.cols())
                {
                    throw std::invalid_argument("BCEWithLogitsLoss::forward: logits and targets must have same shape");
                }

                if (logits.rows() == 0 || logits.cols() == 0)
                {
                    throw std::invalid_argument(
                        "BCEWithLogitsLoss::forward: logits and targets must be non-empty");
                }

                T one=static_cast<T>(1.0);
                // pass through sigmoid
                logits.map_out(this->m_predictions,[one](T e){ return one/(one+std::exp(-e)); });

                
                targets.map_out(this->m_targets,[](T e){ return e; });
                this->has_cache=true;

                // Compute Loss numerically safely using log-sum-exp trick
                // Loss = max(z, 0) - z * y + log(1 + exp(-|z|))
                T zero=static_cast<T>(0.0);
                logits.binary_map_out(targets,this->m_loss_matrix,logits.rows(),logits.cols(),[one,zero](T z,T y){ 
                    T max_z = z > zero ? z : zero;
                    T abs_z = std::abs(z);
                    return max_z - z * y + std::log(one + std::exp(-abs_z));
                });

                T loss=this->m_loss_matrix.sum()(0,0);

                size_t samples=logits.cols();

                return loss/static_cast<T>(samples);
            }

            // predictions(1,batch_size),targets(1,batch_size) -> output(1,batch_size)
            void backward_out(Matrix<T> &dZ_out)
            {
                if (!this->has_cache)
                {
                    throw std::runtime_error("BCEWithLogitsLoss backward_out called before forward!");
                }

                size_t samples=this->m_predictions.cols();
                T norm_factor=static_cast<T>(1.0)/static_cast<T>(samples);

                this->m_predictions.binary_map_out(this->m_targets,dZ_out,this->m_predictions.rows(),this->m_predictions.cols(),[norm_factor](T y_hat,T y){
                    return (y_hat-y)*norm_factor;
                });

                this->has_cache=false;
            }
    };
}