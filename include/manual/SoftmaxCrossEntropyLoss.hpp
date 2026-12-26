#pragma once

#include <cmath>
#include <algorithm>
#include <limits>
#include <type_traits>
#include <stdexcept>
#include "Matrix.hpp"

namespace microtorch::manual
{
    template <typename T>
    class SoftmaxCrossEntropyLoss{
        // const Matrix<T> *targets_ptr=nullptr;

        // temporary buffers for intermediate operations to avoid frequency heap allocations.
        Matrix<T> m_reduceDim0_vals,m_predictions,m_loss_matrix,m_targets;

        bool has_cache=false;

        // logits(out_features,batch_size) -> output(out_features,batch_size)
        void compute_softmax(const Matrix<T> &logits)
        {
            logits.reduce_dim0_out(std::numeric_limits<T>::lowest(),this->m_reduceDim0_vals,[](T result,T e){ return std::max(result,e); });

            logits.binary_map_out(this->m_reduceDim0_vals,this->m_predictions,logits.rows(),logits.cols(),[](T e1,T e2){ return std::exp(e1-e2); });

            this->m_predictions.reduce_dim0_out(static_cast<T>(0.0),this->m_reduceDim0_vals,[](T result,T e){ return result+e; });

            this->m_predictions.binary_map_in_place(this->m_reduceDim0_vals,[](T e1,T e2){ return e1/e2; });
        }

        public:
            SoftmaxCrossEntropyLoss() = default;

            // logits(out_features,batch_size),targets(out_features,batch_size) -> loss(1,1)
            // out_features is the number of classes and targets has dimensions (out_features,batch_size) because we use one hot encoding here.
            T forward(const Matrix<T> &logits,const Matrix<T> &targets)
            {
                if (logits.rows() != targets.rows() || logits.cols() != targets.cols())
                {
                    throw std::invalid_argument("SoftmaxCrossEntropyLoss::forward: logits and targets must have same shape");
                }

                if (logits.rows() == 0 || logits.cols() == 0)
                {
                    throw std::invalid_argument(
                        "SoftmaxCrossEntropyLoss::forward: logits and targets must be non-empty");
                }

                compute_softmax(logits);
                targets.map_out(this->m_targets,[](T e){ return e; });
                this->has_cache=true;

                T epsilon = std::is_same_v<T, float> ? static_cast<T>(1e-7f) : static_cast<T>(1e-15);
                T one=static_cast<T>(1.0);
                T zero=static_cast<T>(0.0);

                this->m_predictions.binary_map_out(targets,this->m_loss_matrix,logits.rows(),logits.cols(),[epsilon,one,zero](T y_hat,T y){
                    return (y>zero)?-y*std::log(std::max(y_hat,epsilon)):zero;
                });

                size_t samples=logits.cols();

                return this->m_loss_matrix.sum()(0,0)/static_cast<T>(samples);
            }
            
            //logits(out_features,batch_size),targets(out_features,batch_size) -> output(out_features,batch_size)
            void backward_out(Matrix<T> &dZ_out)
            {
                if (!this->has_cache)
                {
                    throw std::runtime_error("SoftmaxCrossEntropyLoss backward_out called before forward!");
                }

                size_t samples=this->m_predictions.cols();
                T norm_factor=static_cast<T>(1.0)/static_cast<T>(samples);

                this->m_predictions.binary_map_out(this->m_targets,dZ_out,m_predictions.rows(),m_predictions.cols(),[norm_factor](T y_hat,T y){ return (y_hat-y)*norm_factor; });

                this->has_cache=false;
            }
    };
}