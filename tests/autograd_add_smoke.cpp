#include <cassert>
#include <stdexcept>

#include "autograd/Ops.hpp"

using microtorch::Matrix;
using namespace microtorch::autograd;

int main()
{
    using T=float;
    // bradcasting (2x1) + (1x3) -> (2x3)
    Tensor<T> x({{1.0},{2.0}});
    Tensor<T> y({{10.0,20.0,30.0}});

    auto z=x+y;

    bool threw=false;

    try{
        z.backward(Matrix<T>(1,3,1.0));
    } catch (const std::invalid_argument&){
        threw=true;
    }

    assert(threw);

    // assert shape and values of z tensor
    assert(z.data().rows()==2);
    assert(z.data().cols()==3);

    assert(z.data()(0,0)==11.0);
    assert(z.data()(0,1)==21.0);
    assert(z.data()(0,2)==31.0);
    assert(z.data()(1,0)==12.0);
    assert(z.data()(1,1)==22.0);
    assert(z.data()(1,2)==32.0);

    // Every output receives gradient 1. Broadcasting reduces it to
    // gradient 3 for each x element and 2 for each y element.
    z.backward(Matrix<T>(2,3,1.0));
    assert(x.grad()(0,0)==3.0);
    assert(x.grad()(1,0)==3.0);
    assert(y.grad()(0,0)==2.0);
    assert(y.grad()(0,1)==2.0);
    assert(y.grad()(0,2)==2.0);

    // The same leaf used twice should receive both contributions.
    Tensor<T> a({{5.0}});
    auto twice=a+a;

    twice.backward();
    assert(a.grad()(0,0)==2.0);

    // checking deeper graphs.
    Tensor<T> p({{2.0,3.0}});
    Tensor<T> q({{6.0,1.0}});

    auto mid=p+q; // {{8.0,4.0}}
    auto out=mid+mid; // {{16.0,8.0}}

    assert(mid.data()(0,0)==8.0);
    assert(mid.data()(0,1)==4.0);

    assert(out.data()(0,0)==16.0);
    assert(out.data()(0,1)==8.0);

    out.backward(Matrix<T>(1,2,1.0));

    assert(p.grad()(0,0)==2.0);
    assert(p.grad()(0,1)==2.0);

    assert(q.grad()(0,0)==2.0);
    assert(q.grad()(0,1)==2.0);
}