import torch.nn as nn
import torch.optim as optim

loss_dict = {
    'mse': nn.MSELoss(),
    'mae': nn.L1Loss()
}

optim_dict = {
    'adam': optim.Adam,
    'adamw': optim.AdamW,
    'radam': optim.RAdam,
    'adagrad': optim.Adagrad,
    'sgd': optim.SGD
}

def min_max_scaler(value: float, minimum: float, maximum: float) -> float:
    return value*(maximum-minimum)+minimum

def normalize_score(value: float, mean: float,
                    stdev: float, direction: int) -> float:
    score = 0
    for i in range(len(value)):
        score += (value[i]-mean[i])/stdev[i]*direction[i]
    return score
