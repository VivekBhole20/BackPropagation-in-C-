#include <cassert>
#include <cmath>
#include <iostream>
#include <iomanip>

#include "autograd/Ops.hpp"

using microtorch::Matrix;
using namespace microtorch::autograd;

static void expect_near(float actual, double expected)
{
    const double error = std::fabs(static_cast<double>(actual) - expected);
    if (error >= 1e-5)
    {
        std::cerr << std::setprecision(10)
                  << "actual=" << actual
                  << ", expected=" << expected
                  << ", error=" << error << '\n';
    }
    assert(error < 1e-5);
}

int main()
{
    using T = float;

    // Forward loss and gradients for a two-class, two-sample batch.
    {
        Tensor<T> logits({
            {1.0, 2.0},
            {3.0, 4.0}
        });
        Tensor<T> targets({
            {1.0, 0.0},
            {0.0, 1.0}
        }, false);

        Matrix<T> max_per_sample;
        Matrix<T> sum_exp_per_sample;
        Matrix<T> loss_scratch;

        auto loss = SoftmaxCrossEntropyLossFunc(
            logits, targets, max_per_sample, sum_exp_per_sample, loss_scratch);

        assert(loss.data().rows() == 1);
        assert(loss.data().cols() == 1);
        expect_near(loss.data()(0, 0), 1.126928);

        loss.backward();

        expect_near(logits.grad()(0, 0), -0.440399);
        expect_near(logits.grad()(1, 0),  0.440399);
        expect_near(logits.grad()(0, 1),  0.0596015);
        expect_near(logits.grad()(1, 1), -0.0596015);
    }

    // A non-unit scalar upstream gradient should scale the logits gradients.
    {
        Tensor<T> logits({
            {1.0, 2.0},
            {3.0, 4.0}
        });
        Tensor<T> targets({
            {1.0, 0.0},
            {0.0, 1.0}
        }, false);

        Matrix<T> max_per_sample;
        Matrix<T> sum_exp_per_sample;
        Matrix<T> loss_scratch;

        auto loss = SoftmaxCrossEntropyLossFunc(
            logits, targets, max_per_sample, sum_exp_per_sample, loss_scratch);

        loss.backward(Matrix<T>(1, 1, 2.0));

        expect_near(logits.grad()(0, 0), -0.880797);
        expect_near(logits.grad()(1, 0),  0.880797);
        expect_near(logits.grad()(0, 1),  0.119203);
        expect_near(logits.grad()(1, 1), -0.119203);
    }

    // Large logits should still produce a finite, accurate loss.
    {
        Tensor<T> logits({
            {1000.0},
            {1001.0}
        });
        Tensor<T> targets({
            {0.0},
            {1.0}
        }, false);

        Matrix<T> max_per_sample;
        Matrix<T> sum_exp_per_sample;
        Matrix<T> loss_scratch;

        auto loss = SoftmaxCrossEntropyLossFunc(
            logits, targets, max_per_sample, sum_exp_per_sample, loss_scratch);

        assert(std::isfinite(loss.data()(0, 0)));
        expect_near(loss.data()(0, 0), 0.313262);

        loss.backward();

        expect_near(logits.grad()(0, 0),  0.268941);
        expect_near(logits.grad()(1, 0), -0.268941);
    }
}