#pragma once

#include <memory>
#include <utility>
#include <vector>

#include "Matrix.hpp"
#include "Node.hpp"

namespace microtorch::autograd
{
    template <typename T>
    class HadamardProdBackward : public Node<T> {
        size_t lhs_rows,lhs_cols;
        size_t rhs_rows,rhs_cols;

        Matrix<T> lhs_data;
        Matrix<T> rhs_data;

    public:
        HadamardProdBackward(std::shared_ptr<Node<T>> lhs_node,std::shared_ptr<Node<T>> rhs_node,size_t lhs_rows,size_t lhs_cols,size_t rhs_rows,size_t rhs_cols,const Matrix<T> &lhs_data,const Matrix<T> &rhs_data) : lhs_rows(lhs_rows),lhs_cols(lhs_cols),rhs_rows(rhs_rows),rhs_cols(rhs_cols)
        {
            // by value passed parameter are lvalue and a copy is created and when assigned using std::move a deep copy isnt created but the current memory's handle is moved to the new variable, and same when we pass by const reference no copy is created and then when assigned to class member variable it creates a deep copy.
            // so a deep copy is created only once with both the approaches.
            this->parents.reserve(2);

            if(lhs_node)
                this->rhs_data=rhs_data;
            this->parents.push_back(std::move(lhs_node));
            
            if(rhs_node)
                this->lhs_data=lhs_data;
            this->parents.push_back(std::move(rhs_node));
        }

        std::vector<GradPair<T>> apply(const Matrix<T> &out_grad) override
        {
            std::vector<GradPair<T>> grads;
            grads.reserve(2);

            if(this->parents[0])
            {
                Matrix<T> lhs_grad=out_grad.binary_map(this->rhs_data,out_grad.rows(),out_grad.cols(),[](const T &e1,const T &e2){ return e1*e2; });

                lhs_grad=lhs_grad.reduce_on_shape(lhs_rows,lhs_cols,static_cast<T>(0),[](const T &e1,const T &e2){ return e1+e2; });

                grads.push_back(GradPair<T>{this->parents[0],std::move(lhs_grad)});
            }
            if(this->parents[1])
            {
                Matrix<T> rhs_grad=out_grad.binary_map(this->lhs_data,out_grad.rows(),out_grad.cols(),[](const T &e1,const T &e2){ return e1*e2; });

                rhs_grad=rhs_grad.reduce_on_shape(rhs_rows,rhs_cols,0,[](const T &e1,const T &e2){ return e1+e2; });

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