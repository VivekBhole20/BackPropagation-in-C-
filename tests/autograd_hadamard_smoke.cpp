#include <cassert>

#include "autograd/Ops.hpp"

using microtorch::Matrix;
using namespace microtorch::autograd;

int main()
{
    using T=float;

    // Broadcasted product: (2x1) * (1x3) -> (2x3).
    Tensor<T> lhs({{2.0},{3.0}});
    Tensor<T> rhs({{4.0,5.0,6.0}});

    auto product=lhs*rhs;

    assert(product.data().rows()==2);
    assert(product.data().cols()==3);
    assert(product.data()(0,0)==8.0);
    assert(product.data()(0,1)==10.0);
    assert(product.data()(0,2)==12.0);
    assert(product.data()(1,0)==12.0);
    assert(product.data()(1,1)==15.0);
    assert(product.data()(1,2)==18.0);

    Matrix<T> seed({{1.0,2.0,3.0},{4.0,5.0,6.0}});

    product.backward(seed);

    assert(lhs.grad()(0,0)==32.0);
    assert(lhs.grad()(1,0)==77.0);
    assert(rhs.grad()(0,0)==14.0);
    assert(rhs.grad()(0,1)==19.0);
    assert(rhs.grad()(0,2)==24.0);

    // Repeated input :both gradeints contributions accumulate into a.
    Tensor<T> a({{2.0,3.0}});
    auto square=a*a;

    square.backward(Matrix<T>(1,2,1.0));

    assert(a.grad()(0,0)==4.0);
    assert(a.grad()(0,1)==6.0);

    // Deep graph check

    Tensor<T> x({{2.0,3.0}});
    Tensor<T> y({{7.0,8.0}});

    auto mid=x*y;

    auto z=mid*mid;

    z.backward(Matrix<T>(1,2,1.0));

    assert(x.grad()(0,0)==196.0);
    assert(x.grad()(0,1)==384.0);
    assert(y.grad()(0,0)==56.0);
    assert(y.grad()(0,1)==144.0);

    // mixed operations deep

    Tensor<T> p({{2.0,3.0}});
    Tensor<T> q({{4.0,5.0}});

    auto m=p+q;

    auto n=m*m;

    n.backward(Matrix<T>(1,2,2.0));

    assert(n.data()(0,0)==36.0);
    assert(n.data()(0,1)==64.0);

    assert(p.grad()(0,0)==24.0);
    assert(p.grad()(0,1)==32.0);
    assert(q.grad()(0,0)==24.0);
    assert(q.grad()(0,1)==32.0);
}