import time
import torch
import torch.nn as nn
from torchvision import datasets

# 1. Match your exact hyperparameters
device = torch.device("cpu") # Change to "cuda" or "mps" if benchmarking GPU
in_features = 784
hidden_features = 128
num_classes = 10
batch_size = 64
lr = 0.001
epochs = 100

# 2. Pre-load full MNIST (60,000 images) into contiguous float32 tensors in RAM
# This mirrors loading raw float arrays into C++ memory before the training loop
train_dataset = datasets.MNIST(root="./data", train=True, download=True)
X_train = (train_dataset.data.float() / 255.0).view(-1, in_features).to(device)
y_train = train_dataset.targets.long().to(device)

num_samples = X_train.size(0)

# 3. Define the exact 2-layer MLP architecture
model = nn.Sequential(
    nn.Linear(in_features, hidden_features),
    nn.ReLU(),
    nn.Linear(hidden_features, num_classes)
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=lr)

# 4. Warm-up pass (initializes MKL/OpenMP thread pools so timing isn't skewed)
with torch.no_grad():
    _ = model(X_train[:batch_size])

# 5. Benchmark training loop
start_time = time.perf_counter()

for epoch in range(epochs):
    # Shuffle indices once per epoch (mirrors standard epoch shuffling)
    perm = torch.randperm(num_samples, device=device)
    X_shuffled = X_train[perm]
    y_shuffled = y_train[perm]
    
    epoch_loss = 0.0
    num_batches = 0
    
    for i in range(0, num_samples, batch_size):
        xb = X_shuffled[i : i + batch_size]
        yb = y_shuffled[i : i + batch_size]
        
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        num_batches += 1

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1:3d}/{epochs}] | Avg Loss: {epoch_loss / num_batches:.4f}")

total_time = time.perf_counter() - start_time
print(f"\nTotal Training Time (100 epochs): {total_time:.2f} seconds")