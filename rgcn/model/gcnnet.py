import torch
import torch.nn as nn
from torch_geometric.nn import global_add_pool

from model.gcnblock import GCNBlock
from model.activation import activation

class Predictor(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, act=None):
        super(Predictor, self).__init__()

        self.in_dim = in_dim
        self.out_dim = out_dim

        self.linear = nn.Linear(self.in_dim,
                                self.out_dim)
        nn.init.xavier_uniform_(self.linear.weight)
        self.activation = activation[act] if act is not None else act

    def forward(self, x):
        out = self.linear(x)
        if self.activation is not None:
            out = self.activation(out)
        return out

class GCNNet(torch.nn.Module):
    def __init__(
            self,
            in_dim: int,
            enc_dim: int,
            hidden_dim_com: list[int],
            n_layer: int,
            num_relations: int,
            aggr: str,
            sc: str,
            pred_dim_com: list[int],
            dropout: float,
            act: str
            ):
        super(GCNNet, self).__init__()

        self.linear = nn.Linear(in_dim, enc_dim)
        self.blocks = nn.ModuleList()
        for i, hidden_dim in enumerate(hidden_dim_com):
            self.blocks.append(GCNBlock(n_layer,
                                        enc_dim if i == 0
                                        else hidden_dim_com[i-1],
                                        hidden_dim, hidden_dim, act,
                                        num_relations,
                                        aggr, sc, dropout))
        self.mlp = nn.ModuleList()
        for i, pred_dim in enumerate(pred_dim_com):
            self.mlp.append(Predictor(hidden_dim_com[-1] if i == 0
                                      else pred_dim_com[i-1],
                                      pred_dim, act if
                                      i != len(pred_dim_com) - 1 else None))
        self.dropout = dropout

    def forward(self, x, edge_index, edge_type, batch):
        x = self.linear(x)
        for i, block in enumerate(self.blocks):
            out, edge_index, edge_type = \
                block((x if i == 0 else out),
                      edge_index, edge_type)

        out = global_add_pool(out, batch)
        for i, layer in enumerate(self.mlp):
            out = layer(out)
            if i != len(self.mlp) - 1:
                out = nn.functional.dropout(out, self.dropout)

        return out
