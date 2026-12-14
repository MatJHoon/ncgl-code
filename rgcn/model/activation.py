import torch.nn as nn
activation = {
    'relu': nn.ReLU(),
    'prelu': nn.PReLU(),
    'softplus': nn.Softplus(),
    'sigmoid': nn.Sigmoid(),
    'tanh': nn.Tanh(),
    'leakyrelu': nn.LeakyReLU(),
    'silu': nn.SiLU(),
    'selu': nn.SELU()
}
