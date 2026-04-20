"""
Data Loaders for Graph Neural Networks
======================================
Provides data loading utilities for mini-batch training.
"""

from __future__ import annotations
import torch
from torch.utils.data import Dataset, DataLoader
from torch import Tensor
from typing import List, Optional, Tuple, Dict, Iterator
import numpy as np
from nexusgraph.core.graph import Graph, HeteroGraph
from nexusgraph.core.sampling import NeighborSampler, RandomWalkSampler, MiniBatchSampler


class GraphDataset(Dataset):
    """
    Dataset for multiple graphs.
    
    Args:
        graphs: List of Graph objects
        transform: Optional transform to apply
    """
    
    def __init__(
        self,
        graphs: List[Graph],
        transform: Optional[callable] = None,
    ):
        self.graphs = graphs
        self.transform = transform
    
    def __len__(self) -> int:
        return len(self.graphs)
    
    def __getitem__(self, idx: int) -> Graph:
        graph = self.graphs[idx]
        
        if self.transform is not None:
            graph = self.transform(graph)
        
        return graph
    
    def get(self, idx: int) -> Graph:
        """Get graph by index."""
        return self[idx]


class GraphDataLoader(DataLoader):
    """
    DataLoader for graph data.
    
    Handles batching of graphs with optional neighbor sampling.
    
    Args:
        dataset: GraphDataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of worker processes
        collate_fn: Custom collate function
    """
    
    def __init__(
        self,
        dataset: GraphDataset,
        batch_size: int = 32,
        shuffle: bool = True,
        num_workers: int = 0,
        collate_fn: Optional[callable] = None,
        **kwargs,
    ):
        if collate_fn is None:
            collate_fn = self._collate_graphs
        
        super().__init__(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_fn,
            **kwargs,
        )
    
    @staticmethod
    def _collate_graphs(graphs: List[Graph]) -> Dict[str, Tensor]:
        """
        Collate graphs into batch.
        
        Returns:
            Dictionary with batched tensors
        """
        if len(graphs) == 0:
            return {}
        
        # Get dimensions
        num_graphs = len(graphs)
        total_nodes = sum(g.num_nodes for g in graphs)
        total_edges = sum(g.num_edges for g in graphs)
        
        # Concatenate features
        node_features = []
        node_labels = []
        edge_indices = []
        edge_features = []
        batch_indices = []
        node_offsets = [0]
        
        for i, g in enumerate(graphs):
            if g.node_features is not None:
                node_features.append(g.node_features)
            
            if g.node_labels is not None:
                node_labels.append(g.node_labels)
            
            if g.edge_index is not None:
                # Offset edge indices
                offset = node_offsets[-1]
                edge_idx = g.edge_index.clone()
                edge_idx += offset
                edge_indices.append(edge_idx)
            
            if g.edge_features is not None:
                edge_features.append(g.edge_features)
            
            batch_indices.append(torch.full((g.num_nodes,), i, dtype=torch.long))
            node_offsets.append(node_offsets[-1] + g.num_nodes)
        
        # Concatenate all
        batch = {
            'num_graphs': num_graphs,
            'num_nodes': total_nodes,
            'num_edges': total_edges,
            'batch': torch.cat(batch_indices) if batch_indices else None,
        }
        
        if node_features:
            batch['x'] = torch.cat(node_features, dim=0)
        
        if node_labels:
            batch['y'] = torch.cat(node_labels, dim=0)
        
        if edge_indices:
            batch['edge_index'] = torch.cat(edge_indices, dim=1)
        
        if edge_features:
            batch['edge_attr'] = torch.cat(edge_features, dim=0)
        
        return batch


class NeighborDataLoader:
    """
    DataLoader with neighbor sampling for large graphs.
    
    Args:
        edge_index: Full graph edge connectivity
        num_nodes: Number of nodes
        batch_size: Batch size
        sizes: Sampled neighbor sizes per layer
        shuffle: Whether to shuffle
    """
    
    def __init__(
        self,
        edge_index: Tensor,
        num_nodes: int,
        batch_size: int = 256,
        sizes: List[int] = [-1, -1],
        shuffle: bool = True,
        num_workers: int = 0,
    ):
        self.edge_index = edge_index
        self.num_nodes = num_nodes
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        self.sampler = NeighborSampler(edge_index, sizes, num_nodes)
        self.node_sampler = MiniBatchSampler(num_nodes, batch_size, shuffle)
    
    def __iter__(self) -> Iterator:
        """Iterate over batches with sampling."""
        for batch_nodes in self.node_sampler:
            yield self.sampler.sample(batch_nodes)
    
    def __len__(self) -> int:
        return len(self.node_sampler)


class LinkPredictionDataset(Dataset):
    """
    Dataset for link prediction tasks.
    
    Generates positive and negative edge samples.
    
    Args:
        edge_index: Graph edges
        num_nodes: Number of nodes
        num_neg_samples: Number of negative samples per positive
        training: Whether in training mode
    """
    
    def __init__(
        self,
        edge_index: Tensor,
        num_nodes: int,
        num_neg_samples: int = 1,
        training: bool = True,
        edge_weight: Optional[Tensor] = None,
    ):
        self.edge_index = edge_index
        self.num_nodes = num_nodes
        self.num_neg_samples = num_neg_samples
        self.training = training
        self.edge_weight = edge_weight
        
        # Store positive edges
        self.positive_edges = edge_index.t().tolist()
        
        # Pre-sample negative edges
        self.negative_edges = self._sample_negative_edges()
    
    def _sample_negative_edges(self) -> List[Tuple[int, int]]:
        """Sample negative edges (non-existent edges)."""
        # Build set of existing edges
        existing = set()
        for s, d in self.edge_index.t().tolist():
            existing.add((s, d))
            existing.add((d, s))
        
        # Sample non-existing edges
        neg_edges = []
        attempts = len(self.positive_edges) * self.num_neg_samples * 2
        
        while len(neg_edges) < len(self.positive_edges) * self.num_neg_samples and attempts > 0:
            s = np.random.randint(0, self.num_nodes)
            d = np.random.randint(0, self.num_nodes)
            
            if s != d and (s, d) not in existing:
                neg_edges.append((s, d))
            
            attempts -= 1
        
        return neg_edges
    
    def __len__(self) -> int:
        return len(self.positive_edges)
    
    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        """Get positive and negative edge pair."""
        pos_edge = self.positive_edges[idx]
        
        # Get corresponding negative samples
        start_idx = idx * self.num_neg_samples
        end_idx = start_idx + self.num_neg_samples
        neg_edges = self.negative_edges[start_idx:end_idx]
        
        return {
            'positive_edge': torch.tensor(pos_edge, dtype=torch.long),
            'negative_edges': torch.tensor(neg_edges, dtype=torch.long),
        }


class GraphSAINTDataLoader:
    """
    DataLoader using GraphSAINT sampling.
    
    Args:
        edge_index: Full graph edges
        num_nodes: Number of nodes
        batch_size: Number of root nodes per batch
        sample_depth: Sampling depth
        sample_width: Number of neighbors per node
        method: Sampling method ('node', 'edge', 'layer')
    """
    
    def __init__(
        self,
        edge_index: Tensor,
        num_nodes: int,
        batch_size: int = 256,
        sample_depth: int = 2,
        sample_width: int = 256,
        method: str = 'edge',
    ):
        from nexusgraph.core.sampling import GraphSAINTSampler
        
        self.sampler = GraphSAINTSampler(
            edge_index,
            num_nodes,
            batch_size,
            sample_depth,
            sample_width,
            method,
        )
        self.num_nodes = num_nodes
    
    def __iter__(self):
        """Iterate over sampled subgraphs."""
        for _ in range(max(1, self.num_nodes // self.sampler.batch_size)):
            yield self.sampler.sample_subgraph(self.sampler.batch_size)
    
    def __len__(self) -> int:
        return max(1, self.num_nodes // self.sampler.batch_size)


def create_data_loaders(
    graph: Graph,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    batch_size: int = 32,
    use_sampling: bool = False,
    sample_sizes: List[int] = [-1, -1],
) -> Tuple[GraphDataLoader, GraphDataLoader, GraphDataLoader]:
    """
    Create train/val/test data loaders.
    
    Args:
        graph: Full graph
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        batch_size: Batch size
        use_sampling: Whether to use neighbor sampling
        sample_sizes: Sampler neighbor sizes
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    num_nodes = graph.num_nodes
    indices = np.random.permutation(num_nodes)
    
    train_end = int(num_nodes * train_ratio)
    val_end = int(num_nodes * (train_ratio + val_ratio))
    
    train_nodes = indices[:train_end]
    val_nodes = indices[train_end:val_end]
    test_nodes = indices[val_end:]
    
    if use_sampling:
        loader_class = NeighborDataLoader
        common_kwargs = {
            'edge_index': graph.edge_index,
            'num_nodes': graph.num_nodes,
            'batch_size': batch_size,
            'sizes': sample_sizes,
        }
        
        train_loader = loader_class(**common_kwargs)
        val_loader = loader_class(**common_kwargs)
        test_loader = loader_class(**common_kwargs)
    else:
        train_subgraph = graph.subgraph(torch.tensor(train_nodes))
        val_subgraph = graph.subgraph(torch.tensor(val_nodes))
        test_subgraph = graph.subgraph(torch.tensor(test_nodes))
        
        train_dataset = GraphDataset([train_subgraph])
        val_dataset = GraphDataset([val_subgraph])
        test_dataset = GraphDataset([test_subgraph])
        
        train_loader = GraphDataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = GraphDataLoader(val_dataset, batch_size=batch_size)
        test_loader = GraphDataLoader(test_dataset, batch_size=batch_size)
    
    return train_loader, val_loader, test_loader
