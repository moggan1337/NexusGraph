"""GNN models initialization."""

from nexusgraph.models.gnn.gcn import GCN
from nexusgraph.models.gnn.graphsage import GraphSAGENet
from nexusgraph.models.gnn.gat import GAT, GATv2
from nexusgraph.models.gnn.mpn import MPNNet
from nexusgraph.models.gnn.autoencoder import VGAE

__all__ = [
    "GCN",
    "GraphSAGENet",
    "GAT",
    "GATv2",
    "MPNNet",
    "VGAE",
]
