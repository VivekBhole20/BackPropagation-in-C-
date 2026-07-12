#include <iostream>
#include "Matrix.hpp"
#include "Linear.hpp"
#include "Sigmoid.hpp"
#include "Relu.hpp"
#include "MSELoss.hpp"
#include "SGDOptimizer.hpp"


#define DEBUG(x) { std::cout<<x<<'\n'; }
#define DEBUGVEC(x) { for(int i=0;i<x.size();i++) std::cout<<x[i]<<'\n'; }
#define DEBUG2DVEC(x) { for(int i=0;i<x.size();i++) for(int j=0;j<x[0].size();j++) std::cout<<x[i][j]<<' '; }

int main()
{
    // Linear regression
    Matrix<double> input={{3.6},{-4.0},{4.5},{2.56},{-1.07}};

    Matrix<double> target={{1.5}};

    Linear<double> fc1(5,3);
    Relu<double> act1;
    Linear<double> fc2(3,1);
    // Sigmoid<double> act2;
    MSELoss<double> criterion;

    SGDOptimizer<double> op(0.03);

    op.registerParams(fc1.get_W(),fc1.get_Wgrad());
    op.registerParams(fc1.get_b(),fc1.get_bgrad());

    op.registerParams(fc2.get_W(),fc2.get_Wgrad());
    op.registerParams(fc2.get_b(),fc2.get_bgrad());

    for(int i=0;i<10;++i)
    {
        Matrix<double> z1=fc1.forward(input);
        Matrix<double> a1=act1.forward(z1);
        Matrix<double> z2=fc2.forward(a1);
        // Matrix<double> a2=act2.forward(z2);
        double loss=criterion.forward(z2,target);
    
        std::cout << "Forward Pass Prediction: " << z2(0,0) << '\n';
        std::cout << "Calculated Initial Loss: " << loss << "\n" << '\n';
    
        fc1.zero_grad();
        fc2.zero_grad();
    
        Matrix<double> dA2=criterion.backward();
        // DEBUG("MSE LOSS");
        // Matrix<double> dZ2=act2.backward(dA2);
        // DEBUG("sigmoid 2");
        Matrix<double> dA1=fc2.backward(dA2);
        // DEBUG("linear 2");
        Matrix<double> dZ1=act1.backward(dA1);
        // DEBUG("sigmoid 1");
        fc1.backward(dZ1);
    
        op.step();
    
        std::cout << "=== Backpropagation Step Complete ===" << '\n';
        std::cout << "Gradients successfully evaluated and stored internally within the layer objects." << '\n';
        std::cout << "Ready for Parameter Optimization Step." << '\n';
    }


    return 0;
}