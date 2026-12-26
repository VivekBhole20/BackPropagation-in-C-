#include <cassert>
#include <stdexcept>

#include "autograd/Ops.hpp"

using microtorch::Matrix;
using namespace microtorch::autograd;

int main()
{
    using T = float;

    // Forward, shape preservation, and gradients for negative, zero, and positive inputs.
    {
        Tensor<T> input({
            {-2.0, 0.0, 2.0},
            { 4.0, -5.0, 0.0}
        });

        auto out = Relu(input);

        assert(out.data().rows() == 2);
        assert(out.data().cols() == 3);
        assert(out.data()(0, 0) == 0.0);
        assert(out.data()(0, 1) == 0.0);
        assert(out.data()(0, 2) == 2.0);
        assert(out.data()(1, 0) == 4.0);
        assert(out.data()(1, 1) == 0.0);
        assert(out.data()(1, 2) == 0.0);
        assert(out.requires_grad());
        assert(out.creator());

        bool threw = false;
        try {
            out.backward(Matrix<T>(1, 2, 1.0));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);

        out.backward(Matrix<T>({
            {1.0, 2.0, 3.0},
            {4.0, 5.0, 6.0}
        }));

        assert(input.grad()(0, 0) == 0.0);
        assert(input.grad()(0, 1) == 0.0); // ReLU derivative at zero is zero.
        assert(input.grad()(0, 2) == 3.0);
        assert(input.grad()(1, 0) == 4.0);
        assert(input.grad()(1, 1) == 0.0);
        assert(input.grad()(1, 2) == 0.0);
    }

    // ReLU should propagate through a non-leaf and accumulate both add paths.
    {
        Tensor<T> input({{-1.0, 0.0, 2.0}});
        auto doubled = input + input;
        auto out = Relu(doubled);

        assert(out.data()(0, 0) == 0.0);
        assert(out.data()(0, 1) == 0.0);
        assert(out.data()(0, 2) == 4.0);

        out.backward(Matrix<T>({{3.0, 5.0, 7.0}}));

        assert(input.grad()(0, 0) == 0.0);
        assert(input.grad()(0, 1) == 0.0);
        assert(input.grad()(0, 2) == 14.0);
    }

    // A non-differentiable input should produce a non-differentiable output.
    {
        Tensor<T> input({{-1.0, 0.0, 3.0}}, false);
        auto out = Relu(input);

        assert(out.data()(0, 0) == 0.0);
        assert(out.data()(0, 1) == 0.0);
        assert(out.data()(0, 2) == 3.0);
        assert(!out.requires_grad());
        assert(!out.creator());

        out.backward(Matrix<T>(1, 3, 1.0));
    }

    // No-argument backward uses a unit seed for a scalar output.
    {
        Tensor<T> input({{2.0}});
        auto out = Relu(input);

        assert(out.data()(0, 0) == 2.0);

        out.backward();

        assert(input.grad()(0, 0) == 1.0);
    }
}