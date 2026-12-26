#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "autograd/MLP.hpp"
#include "autograd/SGDOptim.hpp"
#include "autograd/SoftmaxCrossEntropyLoss.hpp"

using namespace microtorch;
using namespace microtorch::autograd;

void check(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

int main()
{
    try
    {
        const float learning_rate = 0.01f;

        MLP<float> model(2, 4, 2);
        auto parameters = model.parameters();
        SGDOptim<float> optimizer(parameters, learning_rate);
        SoftmaxCrossEntropyLoss<float> loss_fn;

        Matrix<float> input_data(2, 2);
        input_data(0, 0) = 1.0f;
        input_data(1, 0) = 0.5f;
        input_data(0, 1) = -0.3f;
        input_data(1, 1) = 1.2f;

        Matrix<float> target_data(2, 2, 0.0f);
        target_data(0, 0) = 1.0f;
        target_data(1, 1) = 1.0f;

        Tensor<float> inputs(std::move(input_data), false);
        Tensor<float> targets(std::move(target_data), false);

        optimizer.zero_grad();

        Tensor<float> logits = model.forward(inputs);
        check(logits.data().rows() == 2 && logits.data().cols() == 2,
              "MLP returned logits with the wrong shape");

        Tensor<float> loss = loss_fn.forward(logits, targets);
        check(loss.data().rows() == 1 && loss.data().cols() == 1,
              "Loss should be scalar");
        check(std::isfinite(loss.data()(0, 0)), "Loss is not finite");

        loss.backward();

        std::vector<Matrix<float>> parameters_before;
        bool found_nonzero_gradient = false;

        for (const Tensor<float>& parameter : parameters)
        {
            parameters_before.push_back(parameter.data());

            for (std::size_t r = 0; r < parameter.grad().rows(); ++r)
            {
                for (std::size_t c = 0; c < parameter.grad().cols(); ++c)
                {
                    if (std::fabs(parameter.grad()(r, c)) > 1e-8f)
                        found_nonzero_gradient = true;
                }
            }
        }

        check(found_nonzero_gradient, "Backward produced no parameter gradients");

        optimizer.step();

        bool parameter_changed = false;
        for (std::size_t p = 0; p < parameters.size(); ++p)
        {
            for (std::size_t r = 0; r < parameters[p].data().rows(); ++r)
            {
                for (std::size_t c = 0; c < parameters[p].data().cols(); ++c)
                {
                    const float old_value = parameters_before[p](r, c);
                    const float gradient = parameters[p].grad()(r, c);
                    const float expected = old_value - learning_rate * gradient;
                    const float actual = parameters[p].data()(r, c);

                    check(std::fabs(actual - expected) < 1e-6f,
                          "SGD parameter update is incorrect");

                    if (actual != old_value)
                        parameter_changed = true;
                }
            }
        }

        check(parameter_changed, "SGD did not change any parameter");

        optimizer.zero_grad();
        for (const Tensor<float>& parameter : parameters)
        {
            for (std::size_t r = 0; r < parameter.grad().rows(); ++r)
                for (std::size_t c = 0; c < parameter.grad().cols(); ++c)
                    check(parameter.grad()(r, c) == 0.0f,
                          "zero_grad did not clear a parameter gradient");
        }

        std::cout << "Autograd MLP + SGD smoke test passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Smoke test failed: " << error.what() << '\n';
        return 1;
    }
}