#pragma once

#include <memory>
#include <vector>
#include <utility>
#include <unordered_map>
#include <stdexcept>
#include <cstdint>

#include "Matrix.hpp"
#include "Node.hpp"
#include "TensorImpl.hpp"
#include "Tensor.hpp"
#include "AccumulateGrad.hpp"
#include "Build_Topo.hpp"

namespace microtorch::autograd
{
    template <typename T>
    std::shared_ptr<Node<T>> get_or_create_acc_node(const Tensor<T> &t)
    {
        const auto &impl=t.impl;

        if(!impl || !impl->requires_grad || !impl->is_leaf)
            return nullptr;
        
        if(!impl->creator)
        {
            impl->creator=std::make_shared<AccumulateGrad<T>>(std::weak_ptr<TensorImpl<T>>(impl));
        }

        return impl->creator;
    }

    template <typename T>
    void backward(const std::shared_ptr<Node<T>> &root,const Matrix<T> &seed)
    {
        std::vector<std::shared_ptr<Node<T>>> topo_list=build_topo(root);
        
        if(topo_list.empty())
            return;

        int n=topo_list.size();

        std::unordered_map<const Node<T>*,size_t> idx_mp;

        for(int i=0;i<n;i++)
            idx_mp.emplace(topo_list[i].get(),i);

        std::vector<Matrix<T>> grads(n); //index of creator node, outputs grad

        std::vector<std::uint8_t> has_grad(n,0);

        grads[n-1]=seed;
        has_grad[n-1]=1;

        for(int i=n-1;i>=0;--i)
        {
            if(!has_grad[i])
                continue;
            
            
            std::vector<GradPair<T>> pairs=topo_list[i]->apply(grads[i]);

            topo_list[i]->release_saved();

            for(auto &pair:pairs)
            {
                auto itr=idx_mp.find(pair.target.get());

                if(itr==idx_mp.end())
                    throw std::logic_error("apply for a node returns a target that isnt present in the topology");
                
                const size_t idx=itr->second;
                
                if(!has_grad[idx])
                {
                    grads[idx]=std::move(pair.grad);
                    has_grad[idx]=1;
                }
                else
                    grads[idx].binary_map_in_place(pair.grad,[](const T &e1,const T &e2){ return e1+e2; });
            }
        }
    }

    template <typename T>
    void Tensor<T>::backward()
    {
        if(!impl || !impl->requires_grad || !impl->creator || impl->data.rows()!=1 || impl->data.cols()!=1)
            return;
        
        Matrix<T> seed(impl->data.rows(),impl->data.cols(),1);

        microtorch::autograd::backward(impl->creator,seed);
    }

    template <typename T>
    void Tensor<T>::backward(const Matrix<T> &seed)
    {
        if(!impl || !impl->requires_grad || !impl->creator)
            return;
        
        if(impl->data.rows()!=seed.rows() || impl->data.cols()!=seed.cols())
            throw std::invalid_argument("seed matrix dimensions dont match the dimensions to the tensor's data.");
        
        microtorch::autograd::backward(impl->creator,seed);
    }
}