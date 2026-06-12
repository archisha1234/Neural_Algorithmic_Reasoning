import json

import torch
from torch.utils.data import Dataset

from src.datasets.tokenizer import TraceTokenizer


class TraceDataset(Dataset):

    def __init__(self, json_file):

        with open(json_file, "r") as f:
            self.data = json.load(f)

        self.tokenizer = TraceTokenizer()

    def __len__(self):

        return len(self.data)

    def __getitem__(self, idx):

        trace = self.data[idx]["trace"]

        tokens = self.tokenizer.encode(trace)

        x = torch.tensor(
            tokens[:-1],
            dtype=torch.long
        )

        y = torch.tensor(
            tokens[1:],
            dtype=torch.long
        )

        return x, y


def collate_fn(batch):

    xs, ys = zip(*batch)

    max_len = max(
        x.size(0)
        for x in xs
    )

    padded_x = []
    padded_y = []

    for x, y in zip(xs, ys):

        pad_len = max_len - x.size(0)

        padded_x.append(
            torch.cat(
                [
                    x,
                    torch.zeros(
                        pad_len,
                        dtype=torch.long
                    )
                ]
            )
        )

        padded_y.append(
            torch.cat(
                [
                    y,
                    torch.zeros(
                        pad_len,
                        dtype=torch.long
                    )
                ]
            )
        )

    return (
        torch.stack(padded_x),
        torch.stack(padded_y)
    )