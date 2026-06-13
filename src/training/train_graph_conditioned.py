import torch
import torch.nn as nn

from tqdm import tqdm

from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from src.datasets.graph_trace_dataset import (
    GraphTraceDataset
)

from src.datasets.tokenizer import (
    TraceTokenizer
)

from src.models.graph_conditioned_transformer import (
    GraphConditionedTransformer
)

# Config
DATA_PATH = "data/generated/bfs_dataset.json"

BATCH_SIZE = 16
EPOCHS = 5
LR = 1e-3

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

# Collate Function
def collate_fn(batch):

    graphs, tokens = zip(*batch)

    graph_batch = Batch.from_data_list(
        list(graphs)
    )

    max_len = max(
        len(t)
        for t in tokens
    )

    inputs = []
    targets = []

    for t in tokens:

        inp = t[:-1]
        tgt = t[1:]

        pad_len = (
            max_len - 1
            - len(inp)
        )

        inp = torch.cat([
            inp,
            torch.zeros(
                pad_len,
                dtype=torch.long
            )
        ])

        tgt = torch.cat([
            tgt,
            torch.zeros(
                pad_len,
                dtype=torch.long
            )
        ])

        inputs.append(inp)
        targets.append(tgt)

    return (
        graph_batch,
        torch.stack(inputs),
        torch.stack(targets)
    )

# Dataset
dataset = GraphTraceDataset(
    DATA_PATH
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

print(
    "Dataset size:",
    len(dataset)
)

print(
    "Batches:",
    len(loader)
)

# Tokenizer / Vocab
tokenizer = TraceTokenizer(
    max_nodes=500
)

tokenizer_vocab_size = len(
    tokenizer.token_to_id
)

#Model
model = GraphConditionedTransformer(
    vocab_size=tokenizer_vocab_size
).to(DEVICE)

criterion = nn.CrossEntropyLoss(
    ignore_index=0
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR
)

# Training
print(
    "Starting graph-conditioned training..."
)

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    for (
        graph_batch,
        x,
        y
    ) in tqdm(loader):

        graph_batch = graph_batch.to(
            DEVICE
        )

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        logits = model(
            x,
            graph_batch.x,
            graph_batch.edge_index,
            graph_batch.batch
        )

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

    print(
        f"Epoch {epoch + 1}: "
        f"{total_loss / len(loader):.4f}"
    )


# Save Model
torch.save(
    model.state_dict(),
    "graph_conditioned_model.pt"
)

print(
    "Model saved."
)

print(
    "Training complete."
)