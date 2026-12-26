#pragma once

#include <memory>
#include <utility>
#include <stdexcept>

#include "Matrix.hpp"

namespace microtorch::data
{
    template <typename T>
    struct Batch
    {
        Matrix<T> inputs;
        Matrix<T> targets;
    };

    template <typename T>
    class Dataset{
        Matrix<T> m_inputs;
        Matrix<T> m_targets;

    public:
        Dataset(Matrix<T> inputs,Matrix<T> targets) : m_inputs(std::move(inputs)),m_targets(std::move(targets))
        {
            if (this->m_inputs.cols() == 0 || this->m_targets.cols() == 0)
                throw std::invalid_argument("Dataset must contain samples");

            if (this->m_inputs.cols() != this->m_targets.cols())
                throw std::invalid_argument(
                    "Dataset inputs and targets must have the same number of samples");

            if (this->m_inputs.rows() == 0 || this->m_targets.rows() == 0)
                throw std::invalid_argument(
                    "Dataset inputs and targets must have at least one row");
        }

        size_t size() const noexcept { return this->m_inputs.cols(); }

        const Matrix<T>& inputs() const noexcept { return this->m_inputs; }
        const Matrix<T>& targets() const noexcept { return this->m_targets; } 
    };
}
