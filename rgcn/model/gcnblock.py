import torch
import torch.nn as nn
from torch_geometric.nn import RGCNConv

from model.activation import activation

class GatedSkipConnection(nn.Module):
    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            act: str = 'sigmoid'
            ):
        super(GatedSkipConnection, self).__init__()

        self.in_dim = in_dim
        self.out_dim = out_dim

        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.linear_coef_in = nn.Linear(out_dim, out_dim)
        self.linear_coef_out = nn.Linear(out_dim, out_dim)
        self.act = activation[act]

    def forward(self, in_x, out_x):
        if (self.in_dim != self.out_dim):
            in_x = self.linear(in_x)
        z = self.gate_coefficient(in_x, out_x)
        out = torch.mul(z, out_x) + torch.mul(1.0-z, in_x)
        return out

    def gate_coefficient(self, in_x, out_x):
        x1 = self.linear_coef_in(in_x)
        x2 = self.linear_coef_out(out_x)
        return self.act(x1+x2)

class GCNBlock(nn.Module):
    def __init__(
            self,
            n_layer: int,
            in_dim: int,
            hidden_dim: int,
            out_dim: int,
            act: str,
            num_relations: int,
            aggr: str,
            sc: str = 'gsc',
            dropout: float = 0
            ):
        super(GCNBlock, self).__init__()

        self.layers = nn.ModuleList()
        for i in range(n_layer):
            self.layers.append(
                RGCNConv(hidden_dim,
                         out_dim if i == n_layer-1 else hidden_dim,
                         num_relations=num_relations, aggr=aggr)
                        )
        self.act = activation[act]
        self.linear = nn.Linear(in_dim, hidden_dim)
        if sc == 'gsc':
            self.sc = GatedSkipConnection(hidden_dim, out_dim)
        else:
            self.sc = None
        self.dropout_rate = dropout

    def forward(self, x, edge_index, edge_type):
        x = self.linear(x)
        x = nn.functional.dropout(x, self.dropout_rate)
        residual = x
        for i, layer in enumerate(self.layers):
            out = layer((x if i == 0 else out),
                        edge_index, edge_type)
            out = self.act(out)
            out = nn.functional.dropout(out, self.dropout_rate)
        if self.sc is not None:
            out = self.sc(residual, out)
        out = self.act(out)
        return out, edge_index, edge_type
