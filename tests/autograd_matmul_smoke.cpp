#include <cassert>

#include "autograd/Ops.hpp"

using microtorch::Matrix;
using namespace microtorch::autograd;

int main()
{
    using T = float;

    // Single matmul: (2x3) @ (3x2) -> (2x2).
    {
        Tensor<T> lhs({
            {1.0, 2.0, 3.0},
            {4.0, 5.0, 6.0}
        });
        Tensor<T> rhs({
            {7.0,  8.0},
            {9.0, 10.0},
            {11.0, 12.0}
        });

        auto out = matmul(lhs, rhs);

        assert(out.data().rows() == 2);
        assert(out.data().cols() == 2);
        assert(out.data()(0, 0) == 58.0);
        assert(out.data()(0, 1) == 64.0);
        assert(out.data()(1, 0) == 139.0);
        assert(out.data()(1, 1) == 154.0);

        out.backward(Matrix<T>({
            {1.0, 2.0},
            {3.0, 4.0}
        }));

        assert(lhs.grad()(0, 0) == 23.0);
        assert(lhs.grad()(0, 1) == 29.0);
        assert(lhs.grad()(0, 2) == 35.0);
        assert(lhs.grad()(1, 0) == 53.0);
        assert(lhs.grad()(1, 1) == 67.0);
        assert(lhs.grad()(1, 2) == 81.0);

        assert(rhs.grad()(0, 0) == 13.0);
        assert(rhs.grad()(0, 1) == 18.0);
        assert(rhs.grad()(1, 0) == 17.0);
        assert(rhs.grad()(1, 1) == 24.0);
        assert(rhs.grad()(2, 0) == 21.0);
        assert(rhs.grad()(2, 1) == 30.0);
    }

    // Same leaf used as both operands: both matmul contributions must accumulate.
    {
        Tensor<T> a({
            {1.0, 2.0},
            {3.0, 4.0}
        });

        auto out = matmul(a, a);
        out.backward(Matrix<T>({
            {1.0, 1.0},
            {1.0, 1.0}
        }));

        assert(a.grad()(0, 0) == 7.0);
        assert(a.grad()(0, 1) == 11.0);
        assert(a.grad()(1, 0) == 9.0);
        assert(a.grad()(1, 1) == 13.0);
    }

    // Deep graph consisting only of matmul nodes.
    {
        Tensor<T> x({
            {1.0, 2.0},
            {3.0, 4.0}
        });
        Tensor<T> y({
            {2.0, 0.0},
            {1.0, 2.0}
        });
        Tensor<T> z({
            {1.0, 1.0},
            {0.0, 2.0}
        });

        auto xy = matmul(x, y);
        auto out = matmul(xy, z);

        assert(out.data()(0, 0) == 4.0);
        assert(out.data()(0, 1) == 12.0);
        assert(out.data()(1, 0) == 10.0);
        assert(out.data()(1, 1) == 26.0);

        out.backward(Matrix<T>(2, 2, 1.0));

        assert(x.grad()(0, 0) == 4.0);
        assert(x.grad()(0, 1) == 6.0);
        assert(x.grad()(1, 0) == 4.0);
        assert(x.grad()(1, 1) == 6.0);

        assert(y.grad()(0, 0) == 8.0);
        assert(y.grad()(0, 1) == 8.0);
        assert(y.grad()(1, 0) == 12.0);
        assert(y.grad()(1, 1) == 12.0);

        assert(z.grad()(0, 0) == 14.0);
        assert(z.grad()(0, 1) == 14.0);
        assert(z.grad()(1, 0) == 12.0);
        assert(z.grad()(1, 1) == 12.0);
    }

    // Deep mixed graph: add -> Hadamard product -> matmul.
    {
        Tensor<T> a({
            {1.0, 2.0},
            {3.0, 4.0}
        });
        Tensor<T> b({
            {2.0, 1.0},
            {0.0, 2.0}
        });
        Tensor<T> c({
            {2.0, 1.0},
            {4.0, 2.0}
        });
        Tensor<T> d({
            {1.0, 2.0},
            {3.0, 1.0}
        });

        auto sum = a + b;
        auto product = sum * c;
        auto out = matmul(product, d);

        assert(out.data()(0, 0) == 15.0);
        assert(out.data()(0, 1) == 15.0);
        assert(out.data()(1, 0) == 48.0);
        assert(out.data()(1, 1) == 36.0);

        out.backward(Matrix<T>({
            {1.0, 0.0},
            {0.0, 1.0}
        }));

        assert(a.grad()(0, 0) == 2.0);
        assert(a.grad()(0, 1) == 3.0);
        assert(a.grad()(1, 0) == 8.0);
        assert(a.grad()(1, 1) == 2.0);

        assert(b.grad()(0, 0) == 2.0);
        assert(b.grad()(0, 1) == 3.0);
        assert(b.grad()(1, 0) == 8.0);
        assert(b.grad()(1, 1) == 2.0);

        assert(c.grad()(0, 0) == 3.0);
        assert(c.grad()(0, 1) == 9.0);
        assert(c.grad()(1, 0) == 6.0);
        assert(c.grad()(1, 1) == 6.0);

        assert(d.grad()(0, 0) == 6.0);
        assert(d.grad()(0, 1) == 12.0);
        assert(d.grad()(1, 0) == 3.0);
        assert(d.grad()(1, 1) == 12.0);
    }
}