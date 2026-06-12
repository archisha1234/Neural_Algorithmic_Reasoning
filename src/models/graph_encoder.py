import torch
import torch.nn as nn

from torch_geometric.nn import (
    SAGEConv,
    global_mean_pool
)


class GraphEncoder(nn.Module):

    def __init__(
        self,
        hidden_dim=128
    ):
        super().__init__()

        self.conv1 = SAGEConv(
            1,
            hidden_dim
        )

        self.conv2 = SAGEConv(
            hidden_dim,
            hidden_dim
        )

    def forward(
        self,
        x,
        edge_index,
        batch
    ):

        x = self.conv1(
            x,
            edge_index
        )

        x = torch.relu(x)

        x = self.conv2(
            x,
            edge_index
        )

        x = torch.relu(x)

        graph_embedding = global_mean_pool(
            x,
            batch
        )

        return graph_embedding