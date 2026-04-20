"""
NexusGraph - Graph Neural Network Framework
============================================
A comprehensive framework for graph neural networks including GCN, GraphSAGE,
GAT, Message Passing Networks, Graph Autoencoders, and Knowledge Graph Embeddings.

Author: moggan1337
License: MIT
"""

__version__ = "1.0.0"
__author__ = "moggan1337"

from nexusgraph.core.graph import Graph, HeteroGraph
from nexusgraph.core.layers import *
from nexusgraph.models.gnn import *
from nexusgraph.data.loaders import GraphDataLoader, NeighborSampler

__all__ = [
    # Core
    "Graph",
    "HeteroGraph",
    # Layers
    "GCNConv",
    "GraphSAGEConv",
    "GATConv",
    "MessagePassingLayer",
    "TransformerConv",
    # Models
    "GCN",
    "GraphSAGE",
    "GAT",
    "GraphAutoencoder",
    "TransE",
    "DistMult",
    "RotatE",
    # Data
    "GraphDataLoader",
    "NeighborSampler",
]
