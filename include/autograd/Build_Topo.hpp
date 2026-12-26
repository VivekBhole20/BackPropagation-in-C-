#pragma once

#include <vector>
#include <unordered_set>
#include <memory>

#include "Node.hpp"

namespace microtorch::autograd::detail{
    template <typename T>
    void dfs_topo(const std::shared_ptr<Node<T>> &node,std::unordered_set<const Node<T>*> &visited,std::vector<std::shared_ptr<Node<T>>> &topo_list)
    {
        if(!node)
            return;
        
        const Node<T> *raw_ptr=node.get();

        if(visited.find(raw_ptr)!=visited.end())
            return;
        
        visited.insert(raw_ptr);
        
        for(const auto &edge:node->parents)
            dfs_topo(edge,visited,topo_list);
        
        topo_list.push_back(node);
    }
}

namespace microtorch::autograd
{
    template <typename T>
    std::vector<std::shared_ptr<Node<T>>> build_topo(const std::shared_ptr<Node<T>> &node)
    {
        std::unordered_set<const Node<T>*> visited;
        std::vector<std::shared_ptr<Node<T>>> topo_list;

        detail::dfs_topo(node,visited,topo_list);

        return topo_list;
    }
}