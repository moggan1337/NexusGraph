"""
NexusGraph Test Suite
"""

import pytest
import torch
import numpy as np

# Import NexusGraph modules
from nexusgraph.core.graph import Graph, HeteroGraph
from nexusgraph.core.layers import GCNConv, GraphSAGEConv, GATConv
from nexusgraph.core.operations import SparseMatrixOps, degree_normalize
from nexusgraph.models.gnn import GCN, GraphSAGENet, GAT
from nexusgraph.models.encoders import TransE, DistMult, RotatE
from nexusgraph.utils import set_seed, count_parameters


class TestGraph:
    """Test Graph data structure."""
    
    def test_create_graph(self):
        """Test creating a basic graph."""
        num_nodes = 10
        edge_index = torch.randint(0, num_nodes, (2, 20))
        node_features = torch.randn(num_nodes, 16)
        
        graph = Graph(
            num_nodes=num_nodes,
            edge_index=edge_index,
            node_features=node_features
        )
        
        assert graph.num_nodes == num_nodes
        assert graph.num_edges == 20
    
    def test_adjacency_matrix(self):
        """Test adjacency matrix computation."""
        num_nodes = 5
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
        
        graph = Graph(num_nodes=num_nodes, edge_index=edge_index)
        adj = graph.adjacency_matrix()
        
        assert adj.shape == (num_nodes, num_nodes)
        assert adj.nnz >= 3  # At least the 3 edges
    
    def test_subgraph(self):
        """Test subgraph extraction."""
        num_nodes = 10
        edge_index = torch.randint(0, num_nodes, (2, 30))
        node_features = torch.randn(num_nodes, 16)
        
        graph = Graph(
            num_nodes=num_nodes,
            edge_index=edge_index,
            node_features=node_features
        )
        
        # Extract subgraph
        nodes = torch.tensor([0, 1, 2, 3])
        subg = graph.subgraph(nodes)
        
        assert subg.num_nodes == 4
        assert subg.node_features is not None


class TestGCN:
    """Test GCN model."""
    
    def test_gcn_forward(self):
        """Test GCN forward pass."""
        num_nodes = 100
        num_features = 64
        num_classes = 10
        
        model = GCN(
            in_channels=num_features,
            hidden_channels=128,
            out_channels=num_classes,
            num_layers=2
        )
        
        x = torch.randn(num_nodes, num_features)
        edge_index = torch.randint(0, num_nodes, (2, 200))
        
        out = model(x, edge_index)
        
        assert out.shape == (num_nodes, num_classes)
    
    def test_gcn_parameters(self):
        """Test parameter counting."""
        model = GCN(in_channels=64, hidden_channels=128, out_channels=10, num_layers=3)
        num_params = count_parameters(model)
        
        assert num_params > 0


class TestGraphSAGE:
    """Test GraphSAGE model."""
    
    def test_graphsage_forward(self):
        """Test GraphSAGE forward pass."""
        model = GraphSAGENet(
            in_channels=64,
            hidden_channels=128,
            out_channels=10,
            num_layers=2,
            aggregator='mean'
        )
        
        x = torch.randn(100, 64)
        edge_index = torch.randint(0, 100, (2, 200))
        
        out = model(x, edge_index)
        
        assert out.shape == (100, 10)


class TestGAT:
    """Test GAT model."""
    
    def test_gat_forward(self):
        """Test GAT forward pass."""
        model = GAT(
            in_channels=64,
            hidden_channels=64,
            out_channels=10,
            num_layers=2,
            heads=4
        )
        
        x = torch.randn(100, 64)
        edge_index = torch.randint(0, 100, (2, 200))
        
        out = model(x, edge_index)
        
        assert out.shape == (100, 10)


class TestKnowledgeGraphEmbeddings:
    """Test knowledge graph embedding models."""
    
    def test_transe(self):
        """Test TransE model."""
        model = TransE(
            num_entities=1000,
            num_relations=50,
            embedding_dim=100
        )
        
        head = torch.randint(0, 1000, (32,))
        relation = torch.randint(0, 50, (32,))
        tail = torch.randint(0, 1000, (32,))
        
        scores = model(head, relation, tail)
        
        assert scores.shape == (32,)
    
    def test_distmult(self):
        """Test DistMult model."""
        model = DistMult(
            num_entities=1000,
            num_relations=50,
            embedding_dim=100
        )
        
        head = torch.randint(0, 1000, (32,))
        relation = torch.randint(0, 50, (32,))
        tail = torch.randint(0, 1000, (32,))
        
        scores = model(head, relation, tail)
        
        assert scores.shape == (32,)


class TestUtilities:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test random seed setting."""
        set_seed(42)
        x1 = torch.randn(5)
        
        set_seed(42)
        x2 = torch.randn(5)
        
        assert torch.allclose(x1, x2)
    
    def test_degree_normalize(self):
        """Test degree normalization."""
        x = torch.randn(10, 4)
        edge_index = torch.randint(0, 10, (2, 20))
        
        x_norm = degree_normalize(x, edge_index)
        
        assert x_norm.shape == x.shape


def pytest_configure(config):
    """Pytest configuration."""
    config.addinivalue_line("markers", "slow: marks tests as slow")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
