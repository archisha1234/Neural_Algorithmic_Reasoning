import json
from pathlib import Path

import networkx as nx
from tqdm import tqdm

from generate_graphs import generate_graph
from bfs_trace import bfs_trace


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_FILE = (
    ROOT
    / "data"
    / "generated"
    / "bfs_dataset.json"
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

dataset = []

NUM_GRAPHS = 5000

for _ in tqdm(range(NUM_GRAPHS)):

    G = generate_graph(
        n_nodes=20,
        edge_prob=0.2
    )

    if not nx.is_connected(G):
        continue

    trace = bfs_trace(G)

    sample = {
        "num_nodes": G.number_of_nodes(),
        "edges": list(G.edges()),
        "trace": trace
    }

    dataset.append(sample)

with open(
    OUTPUT_FILE,
    "w"
) as f:

    json.dump(
        dataset,
        f,
        indent=2
    )

print(
    f"Saved {len(dataset)} graphs to "
    f"{OUTPUT_FILE}"
)