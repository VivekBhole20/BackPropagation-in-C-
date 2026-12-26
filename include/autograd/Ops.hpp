#pragma once

#include <vector>
#include <memory>
#include <functional>
#include <algorithm>
#include <cmath>
#include <limits>

#include "Node.hpp"
#include "Tensor.hpp"
#include "Matrix.hpp"
#include "AddBackward.hpp"
#include "HadamardProdBackward.hpp"
#include "MatMulBackward.hpp"
#include "ReluBackward.hpp"
#include "SoftmaxCrossEntropyLossBackward.hpp"
#include "AutogradUtils.hpp"

namespace microtorch::autograd
{
    template <typename T>
    Tensor<T> operator+(const Tensor<T> &lhs,const Tensor<T> &rhs)
    {
        // if lhs and rhs are leaf then create accumulate grad nodes else get its creator

        std::shared_ptr<Node<T>> lhs_node=nullptr,rhs_node=nullptr;

        if(lhs.requires_grad())
            lhs_node=lhs.is_leaf() ? get_or_create_acc_node(lhs) : lhs.creator();
        
        if(rhs.requires_grad())
            rhs_node=rhs.is_leaf() ? get_or_create_acc_node(rhs) : rhs.creator();
        
        size_t m=std::max(lhs.data().rows(),rhs.data().rows());
        size_t n=std::max(lhs.data().cols(),rhs.data().cols());

        Matrix<T> out_mat=lhs.data().binary_map(rhs.data(),m,n,[](const T &e1,const T &e2){ return e1+e2; });

        bool req_grad=lhs.requires_grad() || rhs.requires_grad();

        Tensor<T> out(std::move(out_mat),req_grad,req_grad ? std::make_shared<AddBackward<T>>(std::move(lhs_node),std::move(rhs_node),lhs.data().rows(),lhs.data().cols(),rhs.data().rows(),rhs.data().cols()) : nullptr,false);

        return out;
    }

    template <typename T>
    Tensor<T> operator*(const Tensor<T> &lhs,const Tensor<T> &rhs)
    {
        // if lhs and rhs are leaf then create accumulate grad nodes else get its creator

        std::shared_ptr<Node<T>> lhs_node=nullptr,rhs_node=nullptr;

        if(lhs.requires_grad())
            lhs_node=lhs.is_leaf() ? get_or_create_acc_node(lhs) : lhs.creator();
        
        if(rhs.requires_grad())
            rhs_node=rhs.is_leaf() ? get_or_create_acc_node(rhs) : rhs.creator();
        
        size_t m=std::max(lhs.data().rows(),rhs.data().rows());
        size_t n=std::max(lhs.data().cols(),rhs.data().cols());

        Matrix<T> out_mat=lhs.data().binary_map(rhs.data(),m,n,[](const T &e1,const T &e2){ return e1*e2; });

        bool req_grad=lhs.requires_grad() || rhs.requires_grad();

        Tensor<T> out(std::move(out_mat),req_grad,req_grad ? std::make_shared<HadamardProdBackward<T>>(std::move(lhs_node),std::move(rhs_node),lhs.data().rows(),lhs.data().cols(),rhs.data().rows(),rhs.data().cols(),lhs.data(),rhs.data()) : nullptr,false);

        return out;
    }

    template <typename T>
    Tensor<T> matmul(const Tensor<T> &lhs,const Tensor<T> &rhs)
    {
        // if lhs and rhs are leaf then create accumulate grad nodes else get its creator.

        std::shared_ptr<Node<T>> lhs_node=nullptr,rhs_node=nullptr;

        if(lhs.requires_grad())
            lhs_node=lhs.is_leaf() ? get_or_create_acc_node(lhs) : lhs.creator();
        
        if(rhs.requires_grad())
            rhs_node=rhs.is_leaf() ? get_or_create_acc_node(rhs) : rhs.creator();
        
        Matrix<T> out_mat=lhs.data().matrix_multiplication(rhs.data());

        bool req_grad=lhs.requires_grad() || rhs.requires_grad();

        Tensor<T> out(std::move(out_mat),req_grad,req_grad ? std::make_shared<MatMulBackward<T>>(std::move(lhs_node),std::move(rhs_node),lhs.data(),rhs.data()) : nullptr,false);

        return out;
    }

    template <typename T>
    Tensor<T> Relu(const Tensor<T> &mat)
    {
        std::shared_ptr<Node<T>> mat_node=nullptr;

        if(mat.requires_grad())
            mat_node=mat.is_leaf() ? get_or_create_acc_node(mat) : mat.creator();

        T zero=static_cast<T>(0);
        
        Matrix<T> out_mat=mat.data().map([zero](const T &e){ return e>zero ? e : zero; });

        bool req_grad=mat.requires_grad();

        Tensor<T> out(std::move(out_mat),req_grad,req_grad ? std::make_shared<ReluBackward<T>>(std::move(mat_node),mat.data()) : nullptr,false);

        return out;
    }

    template <typename T>
    Tensor<T> SoftmaxCrossEntropyLossFunc(const Tensor<T> &logits,const Tensor<T> &targets,Matrix<T> &m_max_per_logit,Matrix<T> &m_sum_exp_per_logit,Matrix<T> &m_loss_matrix)
    {
        // logits -> (numClasses,N) is a non leaf tensor
        // targets -> (numClasses,N) is a leaf tensor
        // m_max_per_logit -> (1,N)
        // m_sum_exp_per_logit -> (1,N)
        // m_loss_matrix -> (numClasses,N)
        if (logits.data().rows() != targets.data().rows() ||
        logits.data().cols() != targets.data().cols())
        {
            throw std::invalid_argument(
                "SoftmaxCrossEntropyLoss: logits and targets must have the same shape");
        }

        if (logits.data().rows() == 0 || logits.data().cols() == 0)
        {
            throw std::invalid_argument(
                "SoftmaxCrossEntropyLoss: logits and targets must be non-empty");
        }

        logits.data().reduce_on_shape_out(m_max_per_logit,1,logits.data().cols(),std::numeric_limits<T>::lowest(),[](const T &e1,const T &e2){ return std::max(e1,e2); });
        
        // predictions -> (numClasses,N)
        Matrix<T> predictions=logits.data().binary_map(m_max_per_logit,logits.data().rows(),logits.data().cols(),[](const T &e1,const T &e2){ return std::exp(e1-e2); });

        predictions.reduce_on_shape_out(m_sum_exp_per_logit,1,predictions.cols(),static_cast<T>(0),[](const T &e1,const T &e2){ return e1+e2; });

        predictions.binary_map_in_place(m_sum_exp_per_logit,[](const T &e1,const T &e2){ return e1/e2; });

        //prediction calculation ends here
        // softmax calculation ends here

        // below is the log sum trick to get the loss

        m_sum_exp_per_logit.map_in_place([](const T &e){ return std::log(e); });

        // m_sum_exp_per_logit.binary_map_in_place(m_max_per_logit,[](const T &e1,const T &e2){ return e1+e2; });

        logits.data().binary_map_out(m_max_per_logit,m_loss_matrix,logits.data().rows(),logits.data().cols(),[](const T &e1,const T &e2){ return e1-e2; });

        // above we subtract maxi of each sample from all xi's over i=1 to N, instead of having the max seprately be added after calculting yic-xic, instead we first calculate yic(xic-mi). We do this for numerical stability for float data type.

        // Reuse m_max_per_logit for sum(target * (logit-max)) per sample.
        m_loss_matrix.binary_map_in_place(targets.data(),[](const T &e1,const T &e2){ return e1*e2; });

        m_loss_matrix.reduce_on_shape_out(m_max_per_logit,1,logits.data().cols(),static_cast<T>(0),[](const T &e1,const T &e2){ return e1+e2; });

        // Per-sample loss = log-sum-exp - sum(target * logit).

        m_sum_exp_per_logit.binary_map_in_place(m_max_per_logit,[](const T &e1,const T &e2){ return e1-e2; });

        // mat_out -> (1,1);
        Matrix<T> mat_out=m_sum_exp_per_logit.sum();
        size_t samples=logits.data().cols();

        mat_out(0,0)/=static_cast<T>(samples);

        bool req_grad=logits.requires_grad();

        std::shared_ptr<Node<T>> logits_node=nullptr;

        if(logits.requires_grad())
            logits_node=logits.is_leaf() ? get_or_create_acc_node(logits) : logits.creator();

        Tensor<T> out(std::move(mat_out),req_grad,req_grad ? std::make_shared<SoftmaxCrossEntropyLossBackward<T>>(std::move(logits_node),predictions,targets.data()) : nullptr,false);

        return out;
    }
}