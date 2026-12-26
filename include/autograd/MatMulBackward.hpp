#pragma once

#include <memory>
#include <utility>
#include <vector>

#include "Matrix.hpp"
#include "Node.hpp"

namespace microtorch::autograd
{
    template<typename T>
    class MatMulBackward : public Node<T> {
        Matrix<T> lhs_data;
        Matrix<T> rhs_data;

    public:
        MatMulBackward(std::shared_ptr<Node<T>> lhs_node,std::shared_ptr<Node<T>> rhs_node,const Matrix<T> &lhs_data,const Matrix<T> &rhs_data)
        {
            this->parents.reserve(2);
            if(lhs_node)
                this->rhs_data=rhs_data.transpose();
            this->parents.push_back(std::move(lhs_node));

            if(rhs_node)
                this->lhs_data=lhs_data.transpose();
            this->parents.push_back(std::move(rhs_node));
        }

        std::vector<GradPair<T>> apply(const Matrix<T> &out_grad) override
        {
            std::vector<GradPair<T>> grads;
            grads.reserve(2);

            if(this->parents[0])
            {
                Matrix<T> lhs_grad=out_grad.matrix_multiplication(rhs_data);

                grads.push_back(GradPair<T>{this->parents[0],std::move(lhs_grad)});
            }

            if(this->parents[1])
            {
                Matrix<T> rhs_grad=this->lhs_data.matrix_multiplication(out_grad);

                grads.push_back(GradPair<T>{this->parents[1],std::move(rhs_grad)});
            }

            return grads;
        }

        void release_saved() override
        {
            this->lhs_data=Matrix<T>();
            this->rhs_data=Matrix<T>();
        }
    };
}