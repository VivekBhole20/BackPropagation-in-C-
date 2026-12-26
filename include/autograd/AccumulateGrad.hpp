#pragma once

#include <vector>
#include <memory>
#include <utility>

#include "Matrix.hpp"
#include "Node.hpp"
#include "TensorImpl.hpp"

namespace microtorch::autograd
{

    template <typename T>
    class AccumulateGrad final : public Node<T> {
        std::weak_ptr<TensorImpl<T>> target;

    public:
        explicit AccumulateGrad(std::weak_ptr<TensorImpl<T>> target) : target(std::move(target)) {}

        std::vector<GradPair<T>> apply(const Matrix<T> &out_grad) override
        {
            if(auto impl=target.lock())
            {
                impl->grad.binary_map_in_place(out_grad,[](T e1,T e2){ return e1+e2; });
            }

            return {};
        }
    };
}