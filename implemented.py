import torch
import torch.nn as nn #basic building blocks for graphs


torch.manual_seed(42)
# idea is to just define a simple model 
# it is made of 2 linear layers and a ReLU activation function in between
model = nn.Sequential( #model that depends on the order of layers rather than the name of the layers
    nn.Linear(16, 32), # model[0]
    #it creates a matrix W - weights 16x32 and bias vector b 32x1 such that the output is y = Wx + b
    nn.ReLU(),        # model[0]
    #nonlinear fuction that replaces negative values with 0 and keeps positive values as they are
    nn.Linear(32, 16) # model[0]
)
#how many parameters are there in the model?
# 16x32 +32 + 32x16 + 16 = 512 + 32 + 512 + 16 = 1072 parameters

# input 
vocabulary = {
    "I": 0,
    "love": 1,
    "machine": 2,
    "learning": 3
}

# converting input into token IDs
tokens = torch.tensor([[0, 1, 2, 3]])

# embedding layer
embedding = nn.Embedding(
    num_embeddings=4,  # Number of unique tokens
    embedding_dim=16   # Number of features per token
)

# Convert token IDs into vectors
x = embedding(tokens)

print(x.shape)
print(embedding.weight)

# Extract layers
layer1 = model[0]
layer2 = model[2]

# Verify layer types
assert isinstance(layer1, nn.Linear)
assert isinstance(layer2, nn.Linear)

# Extract weights and biases
W1 = layer1.weight
b1 = layer1.bias

W2 = layer2.weight
b2 = layer2.bias

# Perform the forward pass manually
z1 = x @ W1.T+b1
h1 = torch.relu(z1)
y = h1 @ W2.T + b2

# Perform the forward pass using PyTorch
output = model(x)

print("Input:", x)
print("First linear layer:", z1)
print("After ReLU:", h1)
print("Second linear layer:", y)
print("Model output:", output)

# Verify that both calculations are equivalent
print(torch.allclose(y, output))