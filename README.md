# Neural Algorithmic Reasoning for Graph Problems
A neuro-symbolic framework for learning graph algorithms from execution traces using Graph Neural Networks and Transformers.

## Overview
Traditional graph neural networks directly predict outputs such as node labels or shortest-path distances.
This project investigates a different approach:

1. Generate symbolic execution traces of graph algorithms.
2. Train neural models to predict algorithmic traces.
3. Execute predicted traces using a symbolic executor.
4. Recover the final algorithmic output.

The goal is to study whether neural networks can learn algorithmic reasoning and generalize to larger graphs than those seen during training.

## Architecture
```
Graph → GraphSAGE Encoder → Graph Embedding → Transformer → BFS Trace Prediction → Symbolic Executor → Final Distances
```

## Features
- Random graph generation
- BFS execution trace generation
- Symbolic BFS executor
- GraphSAGE graph encoder
- Transformer-based trace modeling
- Graph-conditioned trace prediction
- Neural Algorithmic Reasoning pipeline

## Project Structure
```
src/
├── data_generation/
├── datasets/
├── executors/
├── models/
└── training/
```

## Installation
```bash
git clone <repo-url>
cd neural-algorithmic-reasoning

pip install -r requirements.txt
```

## Dataset Generation
```bash
python src/data_generation/create_dataset.py
```
Generated datasets are not tracked by Git.

## Training
Train the trace prediction model:
```bash
python -m src.training.train_trace
```

## Research Goal
Train on small graphs and evaluate whether the learned algorithm generalizes to significantly larger graphs.

Example:
- Train: 20-node graphs
- Test: 50-node graphs
- Test: 100-node graphs
- Test: 200-node graphs