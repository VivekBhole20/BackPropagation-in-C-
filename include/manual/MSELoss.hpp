#pragma once

#include <stdexcept>
#include "Matrix.hpp"

namespace microtorch::manual
{
    template<typename T>
    class MSELoss{
        // temporary buffers for intermediate operations to avoid frequency heap allocations.
        Matrix<T> m_predictions,m_targets,m_tmp_loss;
        bool has_cache=false;

        public:
        // predictions(1,batch_size), targets(1,batch_size) -> loss(1,1)
        T forward(const Matrix<T> &predictions,const Matrix<T> &targets)
        {
            if(predictions.rows()!=targets.rows() || predictions.cols()!=targets.cols())
            {
                throw std::invalid_argument("Incompatible matrix dimensions for calculating MSE Loss");
            }

            if (predictions.rows() == 0 || predictions.cols() == 0)
            {
                throw std::invalid_argument(
                    "MSELoss::forward: predictions and targets must be non-empty");
            }

            predictions.map_out(this->m_predictions,[](T e){ return e; });
            targets.map_out(this->m_targets,[](T e){ return e; });
            this->has_cache=true;

            size_t m=predictions.rows(),n=predictions.cols();

            predictions.binary_map_out(targets,this->m_tmp_loss,predictions.rows(),predictions.cols(),[](T e1,T e2) { 
                T diff=e1-e2;
                return diff*diff;
            } );

            T loss=this->m_tmp_loss.sum()(0,0);

            size_t elements=m*n;

            return (loss)/(static_cast<T>(2.0)*static_cast<T>(elements));
        }

        // predictions(1,batch_size), targets(1,batch_size) -> dA(1,batch_size)
        void backward_out(Matrix<T> &dA_out)
        {   
            if(!this->has_cache)
            {
                throw std::runtime_error("MSELoss backward_out called before forward!");
            }

            // to be replaced after wards for a matrix operation
            size_t m=this->m_predictions.rows(),n=this->m_predictions.cols();

            T elements=static_cast<T>(m*n);

            this->m_predictions.binary_map_out(this->m_targets,dA_out,this->m_predictions.rows(),this->m_predictions.cols(),[elements](T e1,T e2) { return (e1-e2)/elements; });

            this->has_cache=false;
        }
    };
}