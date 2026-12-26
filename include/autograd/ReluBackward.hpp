#pragma once

#include <vector>
#include <memory>
#include <utility>

#include "Matrix.hpp"
#include "Node.hpp"

namespace microtorch::autograd
{
    template <typename T>
    class ReluBackward : public Node<T>{
        Matrix<T> mat_data;

    public:
        ReluBackward(std::shared_ptr<Node<T>> mat_node,const Matrix<T> &mat_data)
        {
            this->parents.reserve(1);

            T zero=static_cast<T>(0);
            T one=static_cast<T>(1);
            
            if(mat_node)
                this->mat_data=mat_data.map([zero,one](const T &e){ return e>zero ? one : zero; });

            this->parents.push_back(std::move(mat_node));
        }

        std::vector<GradPair<T>> apply(const Matrix<T> &out_grad) override
        {
            std::vector<GradPair<T>> grads;
            grads.reserve(1);

            if(this->parents[0])
            {
                Matrix<T> mat_grad=out_grad.binary_map(this->mat_data,this->mat_data.rows(),this->mat_data.cols(),[](const T &e1,const T &e2){ return e1*e2; });

                grads.push_back(GradPair<T>{this->parents[0],std::move(mat_grad)});
            }

            return grads;
        }

        void release_saved() override
        {
            this->mat_data=Matrix<T>{};
        }
    };
}