import torch
import torch.nn as nn
import torch.optim as optim
import time


#torch.set_num_threads(8)
torch.set_num_threads(1)
# Define your small MLP
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(784, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# Synthetic dataset
batch_size = 64
batches_per_epoch = 50
epochs = 100

X = torch.randn(batch_size * batches_per_epoch, 784)
y = torch.randint(0, 10, (batch_size * batches_per_epoch,))

model = Net()
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Benchmark
start = time.time()
for epoch in range(epochs):
    for b in range(batches_per_epoch):
        xb = X[b*batch_size:(b+1)*batch_size]
        yb = y[b*batch_size:(b+1)*batch_size]

        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
end = time.time()

print(f"Finished {epochs} epochs in {end-start:.2f} seconds")
