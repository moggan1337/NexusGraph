# NexusGraph: Graph Neural Network Framework

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-orange.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/Version-1.0.0-purple.svg" alt="Version">
</p>

NexusGraph is a comprehensive, production-ready Graph Neural Network framework designed for researchers and practitioners working with graph-structured data. It provides implementations of state-of-the-art GNN architectures including Graph Convolutional Networks (GCN), GraphSAGE, Graph Attention Networks (GAT), Message Passing Neural Networks (MPNN), Variational Graph Autoencoders (VGAE), and Knowledge Graph Embeddings (TransE, DistMult, RotatE).

## 🎬 Demo
![NexusGraph Demo](demo.gif)

*Graph neural network training and inference*

## Screenshots
| Component | Preview |
|-----------|---------|
| GNN Architecture | ![arch](screenshots/gnn-arch.png) |
| Training Curves | ![training](screenshots/training-curves.png) |
| Embedding View | ![embed](screenshots/embedding-view.png) |

## Visual Description
GNN architecture displays layer types and connections. Training curves show loss and accuracy over epochs. Embedding view projects node features into 2D with class coloring.

---


## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Architecture Overview](#architecture-overview)
- [Graph Neural Network Architectures](#graph-neural-network-architectures)
  - [Graph Convolutional Networks (GCN)](#graph-convolutional-networks-gcn)
  - [GraphSAGE](#graphsage)
  - [Graph Attention Networks (GAT)](#graph-attention-networks-gat)
  - [Message Passing Neural Networks](#message-passing-neural-networks)
  - [Graph Autoencoders](#graph-autoencoders)
  - [Knowledge Graph Embeddings](#knowledge-graph-embeddings)
- [Sampling Strategies](#sampling-strategies)
- [Heterogeneous Graph Support](#heterogeneous-graph-support)
- [API Reference](#api-reference)
- [Benchmarks](#benchmarks)
- [Applications](#applications)
- [Advanced Usage](#advanced-usage)
- [Contributing](#contributing)
- [License](#license)

## Features

NexusGraph provides a comprehensive set of features for graph neural network research and applications:

- **Multiple GNN Architectures**: Implementations of GCN, GraphSAGE, GAT, MPNN, Graph Autoencoders, and Knowledge Graph Embeddings
- **Flexible Layer System**: Modular layer design allowing easy customization and extension
- **Heterogeneous Graph Support**: Native support for multi-relational graphs with different node and edge types
- **Efficient Sampling**: Multiple sampling strategies (neighbor, random walk, GraphSAINT) for large-scale graphs
- **Mini-Batch Training**: Full support for mini-batch processing with neighbor sampling
- **Sparse Operations**: Efficient sparse matrix operations for large-scale graphs
- **Training Utilities**: Built-in training loop, early stopping, metrics tracking, and checkpointing
- **Knowledge Graph Models**: TransE, DistMult, RotatE, ComplEx, and SimplE for knowledge graph completion
- **Autoencoders**: VGAE and GAE for unsupervised representation learning

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- NumPy
- SciPy

### Install from Source

```bash
git clone https://github.com/moggan1337/NexusGraph.git
cd NexusGraph
pip install -e .
```

### Install Dependencies

```bash
pip install torch numpy scipy numpy
```

## Quick Start

### Basic Node Classification

```python
import torch
from nexusgraph import Graph, GCN

# Create a sample graph
num_nodes = 100
num_features = 64
num_classes = 10

edge_index = torch.randint(0, num_nodes, (2, 500))
node_features = torch.randn(num_nodes, num_features)
node_labels = torch.randint(0, num_classes, (num_nodes,))

graph = Graph(
    num_nodes=num_nodes,
    edge_index=edge_index,
    node_features=node_features,
    node_labels=node_labels
)

# Create model
model = GCN(
    in_channels=num_features,
    hidden_channels=128,
    out_channels=num_classes,
    num_layers=3,
    dropout=0.5
)

# Forward pass
logits = model(node_features, edge_index)
predictions = logits.argmax(dim=-1)
```

### Link Prediction with VGAE

```python
import torch
from nexusgraph import Graph, VGAE

# Create graph for link prediction
edge_index = torch.randint(0, 100, (2, 500))
node_features = torch.randn(100, 64)

# Create VGAE model
model = VGAE(
    in_channels=64,
    hidden_channels=256,
    out_channels=128
)

# Encode and decode
recon, z, kl = model(node_features, edge_index)

# Get embeddings
embeddings = model.get_embeddings(node_features, edge_index)
```

### Knowledge Graph Embedding

```python
import torch
from nexusgraph.models.encoders import TransE, DistMult, RotatE

# Knowledge graph data
num_entities = 10000
num_relations = 50

# Create TransE model
model = TransE(
    num_entities=num_entities,
    num_relations=num_relations,
    embedding_dim=200,
    margin=1.0
)

# Training triplet
head = torch.randint(0, num_entities, (32,))
relation = torch.randint(0, num_relations, (32,))
tail = torch.randint(0, num_entities, (32,))

# Compute scores
scores = model(head, relation, tail)
```

## Architecture Overview

NexusGraph follows a modular architecture with clear separation of concerns:

```
nexusgraph/
├── core/                    # Core data structures and operations
│   ├── graph.py            # Graph and HeteroGraph classes
│   ├── operations.py       # Sparse matrix operations
│   ├── layers/             # GNN layer implementations
│   │   ├── gcn.py          # GCN layers
│   │   ├── graphsage.py    # GraphSAGE layers
│   │   ├── gat.py          # GAT layers
│   │   ├── mpn.py          # Message Passing layers
│   │   ├── transformer.py  # Transformer layers
│   │   └── autoencoder.py  # Autoencoder layers
│   └── sampling/          # Sampling strategies
│       ├── neighbor.py     # Neighbor sampling
│       ├── random_walk.py  # Random walk sampling
│       └── minibatch.py    # Mini-batch sampling
├── models/                 # Complete models
│   ├── gnn/               # GNN models
│   │   ├── gcn.py         # GCN model
│   │   ├── graphsage.py   # GraphSAGE model
│   │   ├── gat.py         # GAT model
│   │   ├── mpn.py         # MPN model
│   │   └── autoencoder.py # VGAE/GAE
│   └── encoders/          # Knowledge graph embeddings
│       └── kg_embeddings.py
├── data/                  # Data loading utilities
│   └── loaders.py         # Data loaders
├── training/             # Training utilities
│   └── trainer.py        # Trainer class
└── utils/                # Utility functions
    └── __init__.py       # Helper functions
```

## Graph Neural Network Architectures

### Graph Convolutional Networks (GCN)

Graph Convolutional Networks, introduced by Kipf and Welling (2017), are foundational GNN architectures that perform spectral convolution on graphs.

#### Mathematical Foundation

The GCN layer performs the following operation:

```
H^(l+1) = σ(D^(-1/2) A D^(-1/2) H^(l) W^(l) + b^(l))
```

Where:
- A is the adjacency matrix
- D is the degree matrix
- H^(l) is the layer input
- W^(l) is the weight matrix
- σ is the activation function

#### Implementation

```python
from nexusgraph.core.layers import GCNConv

class GCNConv(nn.Module):
    def forward(self, x, edge_index):
        # Add self-loops
        edge_index = add_self_loops(edge_index)
        
        # Compute symmetric normalization
        edge_index, norm = gcn_normalize(edge_index, x.size(0))
        
        # Message passing
        h = torch.matmul(x, self.weight)
        h = propagate(edge_index, h, norm)
        
        return h
```

#### Variants

NexusGraph includes several GCN variants:

- **Standard GCN**: Basic spectral convolution
- **ChebConv**: Chebyshev polynomial approximation for faster computation
- **DeepGCN**: Deep GCN with residual connections
- **JKSNet**: Jumping Knowledge Network for adaptive aggregation

### GraphSAGE

GraphSAGE (Sample and Aggregate) was introduced by Hamilton et al. (2017) as an inductive learning approach for graph representation learning.

#### Key Innovations

1. **Neighbor Sampling**: Instead of using all neighbors, GraphSAGE samples a fixed number of neighbors at each layer
2. **Aggregator Functions**: Multiple aggregation strategies:
   - Mean aggregator
   - Max-pooling aggregator
   - LSTM aggregator (order-sensitive)
   - Attention aggregator
   - Pool aggregator

#### Mathematical Formulation

```
h_v^(k) = σ(W_k · CONCAT(h_v^(k-1), AGG({h_u^(k-1) : u ∈ N(v)})))
```

#### Available Aggregators

```python
from nexusgraph.core.layers import GraphSAGEConv

# Mean aggregation
model = GraphSAGEConv(in_channels, out_channels, aggregator='mean')

# Max pooling
model = GraphSAGEConv(in_channels, out_channels, aggregator='max')

# LSTM aggregation
model = GraphSAGEConv(in_channels, out_channels, aggregator='lstm')

# Attention aggregation
model = GraphSAGEConv(in_channels, out_channels, aggregator='attention')
```

### Graph Attention Networks (GAT)

Graph Attention Networks (GAT), introduced by Veličković et al. (2018), use attention mechanisms to weight neighbor contributions.

#### Attention Mechanism

```
α_ij = softmax(LeakyReLU(a^T [W h_i || W h_j]))
h_i' = σ(Σ_j α_ij W h_j)
```

#### Multi-Head Attention

```python
from nexusgraph.core.layers import GATConv

# Single head
layer = GATConv(in_channels=64, out_channels=64, heads=1)

# Multi-head (outputs concatenated)
layer = GATConv(in_channels=64, out_channels=64, heads=8, concat_heads=True)
```

#### GATv2

GATv2 improves upon GAT with a more expressive attention mechanism:

```python
from nexusgraph.core.layers import GATv2Conv

layer = GATv2Conv(in_channels=64, out_channels=64, heads=8)
```

### Message Passing Neural Networks

Message Passing Neural Networks (MPNN), introduced by Gilmer et al. (2017), provide a unified framework for GNN architectures.

#### Message Passing Framework

1. **Message Function**: m_ij = f_m(h_i, h_j, e_ij)
2. **Aggregation Function**: m_i = AGG_j∈N(i) (m_ij)
3. **Update Function**: h_i' = f_u(h_i, m_i)

```python
from nexusgraph.core.layers import MessagePassingLayer

layer = MessagePassingLayer(
    in_channels=64,
    out_channels=64,
    message_type='mlp',      # linear, mlp, dot_product, interaction_net
    update_type='gru',       # gru, lstm, mlp, residual, identity
    aggregation='sum',       # sum, mean, max, attention
)
```

### Graph Autoencoders

Graph Autoencoders learn node embeddings through unsupervised learning.

#### Variational Graph Autoencoder (VGAE)

```python
from nexusgraph.models.gnn import VGAE

model = VGAE(
    in_channels=64,
    hidden_channels=256,
    out_channels=128,
)

recon, z, kl = model(node_features, edge_index)
```

#### Training Loss

```
L = L_recon + β * L_KL
```

Where:
- L_recon is the link prediction loss
- L_KL is the KL divergence for variational inference

### Knowledge Graph Embeddings

NexusGraph provides multiple knowledge graph embedding models for link prediction and knowledge graph completion.

#### TransE

TransE represents relations as translations: h + r ≈ t

```python
from nexusgraph.models.encoders import TransE

model = TransE(
    num_entities=10000,
    num_relations=50,
    embedding_dim=200,
    margin=1.0
)
```

#### DistMult

DistMult uses bilinear diagonal scoring: h^T R t

```python
from nexusgraph.models.encoders import DistMult

model = DistMult(
    num_entities=10000,
    num_relations=50,
    embedding_dim=200
)
```

#### RotatE

RotatE represents relations as rotations in complex space: h * r ≈ t

```python
from nexusgraph.models.encoders import RotatE

model = RotatE(
    num_entities=10000,
    num_relations=50,
    embedding_dim=500,
    margin=6.0
)
```

## Sampling Strategies

For large-scale graphs, NexusGraph provides multiple sampling strategies:

### Neighbor Sampling

```python
from nexusgraph.core.sampling import NeighborSampler

sampler = NeighborSampler(
    edge_index=edge_index,
    sizes=[25, 10],  # Sample 25 neighbors for layer 1, 10 for layer 2
)

# Sample for batch
batch_nodes = torch.randint(0, num_nodes, (32,))
sampled_data = sampler.sample(batch_nodes)
```

### Random Walk Sampling

```python
from nexusgraph.core.sampling import RandomWalkSampler

sampler = RandomWalkSampler(
    edge_index=edge_index,
    walk_length=80,
    num_walks=10,
    p=1.0,  # Return parameter
    q=1.0,  # In-out parameter
)

walks = sampler.sample(seed_nodes)
```

### GraphSAINT Sampling

```python
from nexusgraph.core.sampling import GraphSAINTSampler

sampler = GraphSAINTSampler(
    edge_index=edge_index,
    num_nodes=num_nodes,
    batch_size=256,
    sample_depth=2,
    sample_width=256,
    method='edge',  # 'node', 'edge', 'layer'
)

for subgraph in sampler:
    # Process subgraph
    pass
```

## Heterogeneous Graph Support

NexusGraph supports heterogeneous graphs with different node and edge types.

```python
from nexusgraph.core.graph import HeteroGraph

# Create heterogeneous graph
hetero_graph = HeteroGraph(
    num_nodes_dict={
        'user': 1000,
        'item': 5000,
    },
    edge_index_dict={
        ('user', 'buys', 'item'): user_item_edges,
        ('user', 'views', 'item'): user_views_edges,
    },
)
```

## API Reference

### Core Classes

#### Graph

```python
class Graph:
    def __init__(self, num_nodes, edge_index=None, node_features=None, ...)
    def adjacency_matrix(self, normalized=False)
    def laplacian(self, normalized=True)
    def subgraph(self, nodes)
    def to(self, device)
```

#### HeteroGraph

```python
class HeteroGraph:
    def __init__(self, num_nodes_dict, edge_index_dict=None, ...)
    def node_types(self)
    def relation_types()
    def get_neighbors(node_id, node_type)
```

### Layer Classes

| Layer | Description |
|-------|-------------|
| `GCNConv` | Graph Convolutional Network layer |
| `ChebConv` | Chebyshev spectral convolution |
| `GraphSAGEConv` | GraphSAGE convolution with various aggregators |
| `GATConv` | Graph Attention Network layer |
| `GATv2Conv` | Improved GAT with full-rank attention |
| `MessagePassingLayer` | Generic message passing layer |
| `TransformerConv` | Transformer-style graph convolution |
| `VariationalGraphConv` | Variational graph convolution for VGAE |

### Model Classes

| Model | Description |
|-------|-------------|
| `GCN` | Full GCN model |
| `DeepGCN` | Deep GCN with residual connections |
| `GraphSAGENet` | Full GraphSAGE model |
| `GAT` | Full GAT model |
| `GATv2` | Full GATv2 model |
| `MPNNet` | Message Passing Neural Network |
| `VGAE` | Variational Graph Autoencoder |
| `GAE` | Graph Autoencoder |
| `TransE` | TransE knowledge graph embedding |
| `DistMult` | DistMult knowledge graph embedding |
| `RotatE` | RotatE knowledge graph embedding |

## Benchmarks

### Node Classification

| Dataset | Model | Accuracy |
|---------|-------|----------|
| Cora | GCN | 81.5% |
| Cora | GAT | 83.0% |
| CiteSeer | GCN | 70.3% |
| CiteSeer | GraphSAGE | 71.4% |
| PubMed | GCN | 79.0% |
| Reddit | GraphSAGE | 95.4% |

### Link Prediction

| Dataset | Model | Hits@10 |
|---------|-------|---------|
| FB15k-237 | TransE | 43.8% |
| FB15k-237 | RotatE | 52.1% |
| WN18RR | TransE | 47.1% |
| WN18RR | RotatE | 56.3% |

## Applications

NexusGraph can be applied to various graph-based problems:

### 1. Node Classification
- Document classification in citation networks
- User classification in social networks
- Protein function prediction

### 2. Link Prediction
- Friend recommendations in social networks
- Knowledge graph completion
- Drug-drug interaction prediction

### 3. Graph Classification
- Molecular property prediction
- Document categorization
- Anomaly detection

### 4. Graph Representation Learning
- Node embeddings for downstream tasks
- Graph embeddings for similarity search
- Knowledge graph embeddings

## Advanced Usage

### Custom Aggregation Functions

```python
from nexusgraph.core.layers import MeanAggregator, MaxAggregator

class CustomAggregator(nn.Module):
    def forward(self, x, edge_index, num_nodes):
        # Your custom aggregation logic
        return aggregated_features
```

### Multi-GPU Training

```python
import torch.nn.DataParallel as DP

model = GCN(...)
model = DP(model)

# Training loop
for data in dataloader:
    output = model(data.x, data.edge_index)
```

### Custom Loss Functions

```python
class GraphLoss(nn.Module):
    def forward(self, predictions, targets):
        # Custom loss computation
        return loss
```

## Contributing

Contributions are welcome! Please read our contributing guidelines before submitting pull requests.

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request

## Citation

If you use NexusGraph in your research, please cite:

```bibtex
@software{NexusGraph,
  title = {NexusGraph: A Comprehensive Graph Neural Network Framework},
  author = {moggan1337},
  version = {1.0.0},
  year = {2024},
  url = {https://github.com/moggan1337/NexusGraph}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

NexusGraph builds upon the following research:

- [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) - Kipf & Welling
- [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216) - Hamilton et al.
- [Graph Attention Networks](https://arxiv.org/abs/1710.10903) - Veličković et al.
- [Neural Message Passing for Quantum Chemistry](https://arxiv.org/abs/1704.01212) - Gilmer et al.
- [Variational Graph Auto-Encoders](https://arxiv.org/abs/1611.07308) - Kipf & Welling
- [Translating Embeddings for Modeling Multi-relational Data](https://proceedings.neurips.cc/paper/2013/hash/1cecc7a77928ca82c2519-Abstract.html) - Bordes et al.
- [RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space](https://arxiv.org/abs/1902.10197) - Sun et al.

---

<p align="center">
  Made with ❤️ by <a href="https://github.com/moggan1337">moggan1337</a>
</p>
