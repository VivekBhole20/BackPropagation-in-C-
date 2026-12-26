#include <vector>
#include <utility>
#include <stdexcept>
#include <iostream>
#include <cmath>
#include <limits>
#include <chrono>

#include "data/MNISTIDXReader.hpp"
#include "data/Dataloader.hpp"
#include "autograd/MLP.hpp"
#include "autograd/SoftmaxCrossEntropyLoss.hpp"
#include "autograd/SGDOptim.hpp"

using namespace microtorch;
using namespace microtorch::autograd;
using namespace microtorch::data;

int main()
{
    using T=float;

    std::cout<<"======== Data Loading Begins ========\n\n";
    // load mnist data and get matrices input and output for training.
    auto [inputs_mat,targets_mat]=load_mnist_idx<T>("data\\mnist\\train-images-idx3-ubyte\\train-images.idx3-ubyte","data\\mnist\\train-labels-idx1-ubyte\\train-labels.idx1-ubyte");

    std::cout<<"Data extracted into matrices\n";

    // create dataset , decalre a batch so that it can be reused and also create and initlize dataloader.
    Dataset<T> dataset(std::move(inputs_mat),std::move(targets_mat));
    Batch<T> batch;
    Dataloader<T> dataloader(dataset,64,true,42);

    std::cout<<"dataset and dataloader initialized with data from matrices\n";

    // initialize model with input, hidden, and output features
    MLP<T> model(784,128,10);
    // declare loss function
    SoftmaxCrossEntropyLoss<T> loss_fn;
    // declare the optimizer and initialize with the parameters from the model and with a learning rate
    const T learning_rate=static_cast<T>(0.001f);
    SGDOptim<T> optimizer(model.parameters(),learning_rate);

    // now start the training loop
    unsigned int num_epochs=100;

    // chrono clockstart to measure training time
    
    const auto training_start = std::chrono::steady_clock::now();
    
    std::cout<<"======== Training Begins ========\n\n";

    for(unsigned int epoch=1;epoch<=num_epochs;++epoch)
    {
        T total_loss=static_cast<T>(0);
        size_t total_samples=0;

        dataloader.reset();

        while(dataloader.next(batch))
        {
            Tensor<T> inputs(std::move(batch.inputs),false);
            Tensor<T> targets(std::move(batch.targets),false);
            // initilalize grads of leaf tensors to zero
            optimizer.zero_grad();
    
            // forward pass for to get logits
            Tensor<T> logits=model.forward(inputs);
    
            // forward pass to get loss
            Tensor<T> loss=loss_fn.forward(logits,targets);
    
            total_loss+=(loss.data()(0,0)*(inputs.data().cols()));
            total_samples+=(inputs.data().cols());
    
            // backwards on loss so that grads for leaf tensors() weight and bias tensors) is calculated
            loss.backward();
    
            // uses optimzer algo to update the data values of leaf tensors(weight and bias tensors) based on its gradients calculted in the above backward pass.
            optimizer.step();
        }

        std::cout<<epoch<<"/"<<num_epochs<<" : Avg Loss : "<<total_loss/static_cast<T>(total_samples)<<'\n';
    }

    const auto training_end = std::chrono::steady_clock::now();
    const std::chrono::duration<double> training_time = training_end - training_start;

    std::cout << "Training time: " << training_time.count() << " seconds\n";

    std::cout<<"======== Testing Begins ========\n\n";

    // testing begins (in future prefer this to be in another file but for now it resides here)

    // load mnist data and get matrices input and output for training.
    auto [test_inputs_mat,test_targets_mat]=load_mnist_idx<T>("data\\mnist\\t10k-images-idx3-ubyte\\t10k-images.idx3-ubyte","data\\mnist\\t10k-labels-idx1-ubyte\\t10k-labels.idx1-ubyte");

    std::cout<<" Test Data extracted into matrices\n";

    // create dataset , decalre a batch so that it can be reused and also create and initlize dataloader.
    Dataset<T> test_dataset(std::move(test_inputs_mat),std::move(test_targets_mat));
    Batch<T> test_batch;
    Dataloader<T> test_dataloader(test_dataset,64,false,42);

    std::cout<<"dataset and dataloader initialized with data from matrices\n";
    
    unsigned int correct=0;
    size_t samples=0;
    while(test_dataloader.next(test_batch))
    {
        // get data into tensors
        Tensor<T> test_inputs(std::move(test_batch.inputs),false);
        Tensor<T> test_targets(std::move(test_batch.targets),false);

        // get the required output logits
        Tensor<T> test_logits=model.forward(test_inputs);

        // calculate the correct classified images
        const Matrix<T> &test_logits_data=test_logits.data();
        const Matrix<T> &test_targets_data=test_targets.data();


        for(size_t c=0;c<test_logits_data.cols();++c)
        {
            size_t max_logit_idx=0,one_hot_idx=0;
            T max_logit=std::numeric_limits<T>::lowest();
            for(size_t r=0;r<test_logits_data.rows();++r)
            {
                if(test_logits_data(r,c)>max_logit)
                {
                    max_logit=test_logits_data(r,c);
                    max_logit_idx=r;
                }
                if(test_targets_data(r,c)==static_cast<T>(1))
                {
                    one_hot_idx=r;
                }
            }

            if(max_logit_idx==one_hot_idx)
                correct++;
        }

        samples+=(test_logits_data.cols());
    }

    std::cout<<"Accuracy on Test dataset : "<<static_cast<T>(correct)/static_cast<T>(samples);
}