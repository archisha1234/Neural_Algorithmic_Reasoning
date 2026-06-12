import json
from pathlib import Path

from torch.utils.data import Dataset

from tokenizer import TraceTokenizer


class BFSDataset(Dataset):

    def __init__(self, dataset_path):

        with open(dataset_path) as f:

            self.data = json.load(f)

        self.tokenizer = TraceTokenizer()

    def __len__(self):

        return len(self.data)

    def __getitem__(self, idx):

        sample = self.data[idx]

        token_ids = self.tokenizer.encode(
            sample["trace"]
        )

        return {

            "edges": sample["edges"],

            "tokens": token_ids
        } 