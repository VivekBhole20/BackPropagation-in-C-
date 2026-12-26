#pragma once

#include <memory>
#include <utility>
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "Matrix.hpp"
#include "Dataset.hpp"

namespace microtorch::data
{
    template <typename T>
    class Dataloader{
        const Dataset<T> &m_dataset;
        size_t m_batch_size;
        bool m_shuffle;
        std::mt19937 m_rng;
        std::vector<size_t> m_indices;
        size_t m_cursor=0;

    public:
        Dataloader(const Dataset<T> &dataset,size_t batch_size,bool shuffle=false,unsigned int seed=42) : m_dataset(dataset),m_batch_size(batch_size),m_shuffle(shuffle),m_rng(seed)
        {
            if(this->m_batch_size==0)
                throw std::invalid_argument("DataLoader batch size must be greater than zero");
            
            this->m_indices.resize(this->m_dataset.size());
            
            reset();
        }

        void reset()
        {
            std::iota(this->m_indices.begin(),this->m_indices.end(),size_t{0});

            if(this->m_shuffle)
                std::shuffle(this->m_indices.begin(),this->m_indices.end(),this->m_rng);
            this->m_cursor=0;
        }

        bool next(Batch<T> &batch)
        {
            if(this->m_cursor>=this->m_indices.size())
                return false;
            
            const size_t count=std::min(this->m_batch_size,this->m_indices.size()-this->m_cursor);

            batch.inputs=Matrix<T>(this->m_dataset.inputs().rows(),count);
            batch.targets=Matrix<T>(this->m_dataset.targets().rows(),count);

            for(size_t c=0;c<count;++c)
            {
                const size_t sample=this->m_indices[this->m_cursor+c];

                for(size_t r=0;r<this->m_dataset.inputs().rows();++r)
                    batch.inputs(r,c)=this->m_dataset.inputs()(r,sample);
                
                for(size_t r=0;r<this->m_dataset.targets().rows();++r)
                    batch.targets(r,c)=this->m_dataset.targets()(r,sample);
                
            }

            this->m_cursor+=count;

            return true;
        }
    };
}