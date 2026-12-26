#pragma once

#include <vector>
#include <memory>

#include "Matrix.hpp"

namespace microtorch::autograd
{
    template <typename T>
    class Node;

    template <typename T>
    struct GradPair{
        std::shared_ptr<Node<T>> target;
        Matrix<T> grad; 
    };


    template <typename T>
    class Node{
    public:
        std::vector<std::shared_ptr<Node<T>>> parents;

        Node()=default;

        virtual ~Node()=default;

        virtual std::vector<GradPair<T>> apply(const Matrix<T> &out_grad)=0;

        virtual void release_saved() {}
    };
}