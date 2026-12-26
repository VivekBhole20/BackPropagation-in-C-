#pragma once

#include "Ops.hpp"

namespace microtorch::autograd
{
    template <typename T>
    class SoftmaxCrossEntropyLoss{
        Matrix<T> m_max_per_logit,m_sum_exp_per_logit,m_loss_matrix;

    public:
        SoftmaxCrossEntropyLoss() = default;

        Tensor<T> forward(const Tensor<T> &logits,const Tensor<T> &targets)
        {
            return SoftmaxCrossEntropyLossFunc(logits,targets,this->m_max_per_logit,this->m_sum_exp_per_logit,this->m_loss_matrix);
        }
    };
}