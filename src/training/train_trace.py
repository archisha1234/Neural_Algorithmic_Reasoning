from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from src.models.transformer_decoder import (
    TransformerDecoder
)

from src.training.trace_dataset import (
    TraceDataset,
    collate_fn
)

from src.datasets.tokenizer import (
    TraceTokenizer
)


print("train_trace.py started")


ROOT = Path(__file__).resolve().parents[2]

dataset_path = (
    ROOT
    / "data"
    / "generated"
    / "bfs_dataset.json"
)

dataset = TraceDataset(dataset_path)

print("Dataset size:", len(dataset))

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    collate_fn=collate_fn
)

print("Number of batches:", len(loader))

tokenizer = TraceTokenizer()

model = TransformerDecoder(
    vocab_size=len(
        tokenizer.token_to_id
    )
)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)

print("Starting training...")

for epoch in range(5):

    total_loss = 0.0

    for x, y in loader:

        logits = model(x)

        loss = criterion(
            logits.reshape(
                -1,
                logits.size(-1)
            ),
            y.reshape(-1)
        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)

    print(
        f"Epoch {epoch + 1}: "
        f"{avg_loss:.4f}"
    )

print("Training complete.")