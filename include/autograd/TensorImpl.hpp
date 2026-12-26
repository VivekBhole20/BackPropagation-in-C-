#pragma once

#include "Matrix.hpp"
#include <vector>
#include <utility>
#include <memory>

namespace microtorch::autograd
{
    template <typename T>
    class Node;

    template <typename T>
    class TensorImpl{
    public:
        Matrix<T> data;
        Matrix<T> grad;

        bool requires_grad;
        std::shared_ptr<Node<T>> creator;
        bool is_leaf;


        TensorImpl() : data(),grad(),requires_grad(false),creator(nullptr),is_leaf(true) {}

        TensorImpl(size_t r,size_t c,bool requires_grad=true,std::shared_ptr<Node<T>> creator=nullptr, bool is_leaf=true) : data(r,c),requires_grad(requires_grad),creator(std::move(creator)),is_leaf(is_leaf) 
        {
            if(this->is_leaf && this->requires_grad)
                this->grad=Matrix<T>(r,c);
        }

        TensorImpl(std::initializer_list<std::initializer_list<T>> d, bool requires_grad=true, std::shared_ptr<Node<T>> creator=nullptr,bool is_leaf=true) : data(std::move(d)),requires_grad(requires_grad),creator(std::move(creator)),is_leaf(is_leaf) 
        {
            if(this->is_leaf && this->requires_grad)
                this->grad=Matrix<T>(this->data.rows(),this->data.cols());
        }
        
        // copy constructor
        TensorImpl(const Matrix<T> &mat,bool requires_grad=true,std::shared_ptr<Node<T>> creator=nullptr,bool is_leaf=true) : data(mat),requires_grad(requires_grad),creator(std::move(creator)),is_leaf(is_leaf)
        {
            if(this->is_leaf && this->requires_grad)
                this->grad=Matrix<T>(this->data.rows(),this->data.cols());
        }

        // move constructor
        TensorImpl(Matrix<T> &&mat,bool requires_grad=true,std::shared_ptr<Node<T>> creator=nullptr,bool is_leaf=true) : data(std::move(mat)),requires_grad(requires_grad),creator(std::move(creator)),is_leaf(is_leaf)
        {
            if(this->is_leaf && this->requires_grad)
                this->grad=Matrix<T>(this->data.rows(),this->data.cols());
        }
    };
}