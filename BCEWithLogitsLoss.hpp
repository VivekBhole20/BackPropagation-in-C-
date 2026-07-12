#pragma once

#include <cmath>
#include "Matrix.hpp"

class BCEWithLogitsLoss{
    Matrix<double> predictions_cache,targets_cache;

    public:
        double forward(Matrix<double> &logits,Matrix<double> &targets)
        {
            // pass through sigmoid
            Matrix<double> predictions=logits.map([](double e){ return static_cast<double>(1.0)/(static_cast<double>(1.0)+std::exp(-e)); });

            
            this->predictions_cache=predictions;
            this->targets_cache=targets;
            
            double epsilon=static_cast<double>(1e-15);

            predictions.binary_map_in_place(targets,[epsilon](double y_hat,double y){ 
                double clamped_y_hat=std::max(epsilon,std::min(static_cast<double>(1.0)-epsilon,y_hat));
                return -(y*std::log(clamped_y_hat)+(1.0-y)*std::log(1.0-clamped_y_hat));
             });

            double loss=predictions.sum();

            size_t elements=logits.rows()*logits.cols();

            return loss/static_cast<double>(elements);
        }

        Matrix<double> backwards()
        {
            size_t elements=this->predictions_cache.rows()*this->predictions_cache.cols();
            double normalization_factor=1.0/static_cast<double>(elements);

            return this->predictions_cache.binary_map(this->targets_cache,[normalization_factor](double y_hat,double y){
                return (y_hat-y)*normalization_factor;
            });
        }
};