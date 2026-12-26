#pragma once

#include <vector>
#include <unordered_set>
#include <memory>
#include <utility>
#include <stdexcept>

#include "Matrix.hpp"
#include "TensorImpl.hpp"
#include "Build_Topo.hpp"

namespace microtorch::autograd
{
    template <typename T>
    class Node;

    template <typename T>
    class Tensor;

    template <typename T>
    std::shared_ptr<Node<T>> get_or_create_acc_node(const Tensor<T> &t);

    template <typename T>
    class Tensor{
        friend std::shared_ptr<Node<T>> get_or_create_acc_node<>(const Tensor<T> &t);

        std::shared_ptr<TensorImpl<T>> impl;
        
    public:
        Tensor() : impl(std::make_shared<TensorImpl<T>>()) {}

        Tensor(size_t r,size_t c,bool requires_grad=true,std::shared_ptr<Node<T>> creator=nullptr,bool is_leaf=true) : impl(std::make_shared<TensorImpl<T>>(r,c,requires_grad,std::move(creator),is_leaf)) {}

        Tensor(std::initializer_list<std::initializer_list<T>> d, bool requires_grad=true, std::shared_ptr<Node<T>> creator=nullptr,bool is_leaf=true) : impl(std::make_shared<TensorImpl<T>>(std::move(d),requires_grad,std::move(creator),is_leaf)) {}

        // copy constructor
        Tensor(const Matrix<T> &mat,bool requires_grad=true,std::shared_ptr<Node<T>> creator=nullptr,bool is_leaf=true) : impl(std::make_shared<TensorImpl<T>>(mat,requires_grad,std::move(creator),is_leaf)) {}

        // move constructor
        Tensor(Matrix<T> &&mat,bool requires_grad=true,std::shared_ptr<Node<T>> creator=nullptr,bool is_leaf=true) : impl(std::make_shared<TensorImpl<T>>(std::move(mat),requires_grad,std::move(creator),is_leaf)) {}

        Matrix<T>& data() { return impl->data; }
        const Matrix<T>& data() const { return impl->data; }

        Matrix<T>& grad() { return impl->grad; }
        const Matrix<T>& grad() const { return impl->grad; }

        bool requires_grad() const noexcept { return impl && impl->requires_grad; }
        
        std::shared_ptr<Node<T>> creator() const noexcept { return impl ?impl->creator:nullptr; }

        bool is_leaf() const noexcept { return impl && impl->is_leaf; }
        
        void accumulate_grad(const Matrix<T> &contribution) {
            if(!impl)
                throw std::logic_error("accumulate_grad called on null Tensor");
            if(!impl->requires_grad || !impl->is_leaf)
                throw std::logic_error("accumulate_grad requires both requires_grad == true and is_leaf == true");
            impl->grad.binary_map_in_place(contribution,[](T e1,T e2){ return e1+e2; } );
        }

        void backward();
        void backward(const Matrix<T> &grad);
    };
}
