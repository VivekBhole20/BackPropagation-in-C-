#pragma once

#include <vector>
#include <memory>
#include <utility>

#include "Matrix.hpp"
#include "Node.hpp"

namespace microtorch::autograd
{
    template <typename T>
    class SoftmaxCrossEntropyLossBackward : public Node<T> {
        Matrix<T> predictions,targets;
    public:
        SoftmaxCrossEntropyLossBackward(std::shared_ptr<Node<T>> logits_node,const Matrix<T> &predictions,const Matrix<T> &targets)
        {
            this->parents.reserve(1);
            if(logits_node)
            {
                this->predictions=predictions;
                this->targets=targets;
            }

            this->parents.push_back(std::move(logits_node));
        }

        std::vector<GradPair<T>> apply(const Matrix<T> &out_grad) override
        {
            std::vector<GradPair<T>> grads;
            grads.reserve(1);
            
            if(this->parents[0])
            {
                T scale=out_grad(0,0)/static_cast<T>(this->predictions.cols());

                Matrix<T> logits_grad=this->predictions.binary_map(this->targets,this->predictions.rows(),this->predictions.cols(),[scale](const T &e1,const T &e2){ return (e1-e2)*scale; });

                grads.push_back(GradPair<T>{this->parents[0],std::move(logits_grad)});
            }

            return grads;
        }

        void release_saved() override
        {
            this->predictions=Matrix<T>();
            this->targets=Matrix<T>();
        }
    };
}