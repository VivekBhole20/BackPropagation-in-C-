#pragma once

#include <memory>
#include <utility>
#include <vector>

#include "Matrix.hpp"
#include "Node.hpp"

namespace microtorch::autograd
{
    template <typename T>
    class AddBackward : public Node<T> {
        size_t lhs_rows,lhs_cols;
        size_t rhs_rows,rhs_cols;

    public:
        AddBackward(std::shared_ptr<Node<T>> lhs_node,std::shared_ptr<Node<T>> rhs_node,size_t lhs_rows,size_t lhs_cols,size_t rhs_rows,size_t rhs_cols) : lhs_rows(lhs_rows),lhs_cols(lhs_cols),rhs_rows(rhs_rows),rhs_cols(rhs_cols)
        {
            this->parents.reserve(2);
            this->parents.push_back(std::move(lhs_node));
            this->parents.push_back(std::move(rhs_node));
        }

        std::vector<GradPair<T>> apply(const Matrix<T> &out_grad) override
        {
            std::vector<GradPair<T>> grads;
            grads.reserve(2);
            
            if(this->parents[0])
            {
                Matrix<T> lhs_grad=out_grad.reduce_on_shape(lhs_rows,lhs_cols,static_cast<T>(0),[](const T &e1,const T &e2){ return e1+e2; });

                grads.push_back(GradPair<T>{this->parents[0],std::move(lhs_grad)});
            }    
            if(this->parents[1])
            {
                Matrix<T> rhs_grad=out_grad.reduce_on_shape(rhs_rows,rhs_cols,static_cast<T>(0),[](const T &e1,const T &e2){ return e1+e2; });

                grads.push_back(GradPair<T>{this->parents[1],std::move(rhs_grad)});
            }

            return grads;
        }
    };
}