import json

import torch

from torch.utils.data import Dataset

from torch_geometric.data import Data

from src.datasets.tokenizer import (
    TraceTokenizer
)


class GraphTraceDataset(
    Dataset
):

    def __init__(self, path):

        with open(path) as f:
            self.data = json.load(f)

        self.tokenizer = (
            TraceTokenizer()
        )

    def __len__(self):

        return len(self.data)

    def __getitem__(self, idx):

        sample = self.data[idx]

        edges = sample["edges"]

        edge_index = []

        for u, v in edges:

            edge_index.append([u, v])
            edge_index.append([v, u])

        edge_index = torch.tensor(
            edge_index,
            dtype=torch.long
        ).t()

        num_nodes = max(
            max(u, v)
            for u, v in edges
        ) + 1

        x = torch.ones(
            (num_nodes, 1)
        )

        graph = Data(
            x=x,
            edge_index=edge_index
        )

        tokens = self.tokenizer.encode(
            sample["trace"]
        )

        return graph, torch.tensor(
            tokens,
            dtype=torch.long
        )