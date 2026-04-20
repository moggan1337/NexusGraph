"""
Mini-Batch Sampling for Large-Scale Graphs
==========================================
Implements various mini-batching strategies for efficient GNN training.
"""

from __future__ import annotations
import torch
import torch.nn as nn
from torch import Tensor
from typing import List, Optional, Tuple, Dict, Callable
from collections import defaultdict
import numpy as np


class MiniBatchSampler:
    """
    Generic Mini-Batch Sampler for graph data.
    
    Args:
        num_nodes: Total number of nodes
        batch_size: Number of nodes per batch
        shuffle: Whether to shuffle nodes
        drop_last: Whether to drop last incomplete batch
    """
    
    def __init__(
        self,
        num_nodes: int,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
    ):
        self.num_nodes = num_nodes
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        
        self.indices = torch.arange(num_nodes)
    
    def __iter__(self):
        """Iterate over batches."""
        if self.shuffle:
            self.indices = torch.randperm(self.num_nodes)
        
        for i in range(0, self.num_nodes, self.batch_size):
            batch = self.indices[i:i + self.batch_size]
            if len(batch) < self.batch_size and self.drop_last:
                continue
            yield batch
    
    def __len__(self) -> int:
        """Number of batches."""
        if self.drop_last:
            return self.num_nodes // self.batch_size
        return (self.num_nodes + self.batch_size - 1) // self.batch_size


class GraphSAINTSampler:
    """
    GraphSAINT: Graph Sampling Based Inductive Learning.
    
    Implements several graph sampling methods:
    - Node sampling
    - Edge sampling
    - Layer sampling
    
    Reference: "GraphSAINT: Graph Sampling Based Inductive Learning" (Zeng et al., 2020)
    
    Args:
        edge_index: Edge connectivity
        num_nodes: Number of nodes
        batch_size: Number of root nodes per batch
        sample_depth: Number of hops to sample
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
        random_state: Optional[int] = None,
    ):
        self.edge_index = edge_index
        self.num_nodes = num_nodes
        self.batch_size = batch_size
        self.sample_depth = sample_depth
        self.sample_width = sample_width
        self.method = method
        
        if random_state is not None:
            np.random.seed(random_state)
        
        self._build_adjacency()
        self._compute_probabilities()
    
    def _build_adjacency(self):
        """Build adjacency list."""
        src, dst = self.edge_index
        
        self.adj = defaultdict(list)
        self.rev_adj = defaultdict(list)
        
        for s, d in zip(src.tolist(), dst.tolist()):
            self.adj[s].append(d)
            self.rev_adj[d].append(s)
        
        self.adj = dict(self.adj)
        self.rev_adj = dict(self.rev_adj)
    
    def _compute_probabilities(self):
        """Compute sampling probabilities for GraphSAINT."""
        degrees = np.array([len(self.adj.get(i, [])) for i in range(self.num_nodes)])
        
        if self.method == 'node':
            # Node sampling: probability proportional to degree
            self.prob = degrees / degrees.sum()
        elif self.method == 'edge':
            # Edge sampling: probability proportional to sum of endpoints
            edge_probs = []
            for s, d in zip(self.edge_index[0].tolist(), self.edge_index[1].tolist()):
                p = (degrees[s] + degrees[d]) / 2
                edge_probs.append(p)
            edge_probs = np.array(edge_probs)
            self.edge_prob = edge_probs / edge_probs.sum()
            self.prob = degrees / degrees.sum()
        else:
            self.prob = np.ones(self.num_nodes) / self.num_nodes
    
    def sample_subgraph(self, num_roots: int) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Sample a subgraph using GraphSAINT method.
        
        Args:
            num_roots: Number of root nodes to sample
            
        Returns:
            Tuple of (sub_edge_index, node_map, edge_weight)
        """
        if self.method == 'edge':
            return self._edge_sample(num_roots)
        elif self.method == 'node':
            return self._node_sample(num_roots)
        elif self.method == 'layer':
            return self._layer_sample(num_roots)
    
    def _edge_sample(self, num_roots: int) -> Tuple[Tensor, Tensor, Tensor]:
        """Edge sampling method."""
        # Sample edges
        num_edges = int(num_roots * 1.5)  # Oversample edges
        sampled_edge_idx = np.random.choice(
            len(self.edge_index[0]),
            size=num_edges,
            replace=False,
            p=self.edge_prob
        )
        
        # Get nodes involved in sampled edges
        nodes = set()
        for idx in sampled_edge_idx:
            nodes.add(self.edge_index[0, idx].item())
            nodes.add(self.edge_index[1, idx].item())
        
        # BFS to expand neighborhood
        frontier = list(nodes)
        for _ in range(self.sample_depth - 1):
            new_frontier = []
            for node in frontier:
                for nbr in self.adj.get(node, []):
                    if nbr not in nodes:
                        nodes.add(nbr)
                        new_frontier.append(nbr)
            frontier = new_frontier
        
        # Relabel nodes
        node_list = list(nodes)
        node_map = {old: new for new, old in enumerate(node_list)}
        
        # Build subgraph edges
        sub_edges = []
        edge_weight = []
        
        for idx in sampled_edge_idx:
            s = self.edge_index[0, idx].item()
            d = self.edge_index[1, idx].item()
            if s in node_map and d in node_map:
                sub_edges.append([node_map[s], node_map[d]])
                edge_weight.append(1.0 / (self.edge_prob[idx] * num_edges))
        
        if len(sub_edges) == 0:
            return torch.empty(2, 0), torch.tensor(node_list), torch.ones(0)
        
        sub_edge_index = torch.tensor(sub_edges, dtype=torch.long).t()
        edge_weight = torch.tensor(edge_weight, dtype=torch.float)
        
        return sub_edge_index, torch.tensor(node_list), edge_weight
    
    def _node_sample(self, num_roots: int) -> Tuple[Tensor, Tensor, Tensor]:
        """Node sampling method."""
        # Sample root nodes
        sampled_nodes = np.random.choice(
            self.num_nodes,
            size=num_roots,
            replace=False,
            p=self.prob
        )
        
        # BFS to get neighbors
        nodes = set(sampled_nodes.tolist())
        frontier = list(nodes)
        
        for _ in range(self.sample_depth):
            new_frontier = []
            for node in frontier:
                neighbors = self.adj.get(node, []) + self.rev_adj.get(node, [])
                for nbr in neighbors:
                    if nbr not in nodes:
                        nodes.add(nbr)
                        new_frontier.append(nbr)
                        if len(nodes) > num_roots * 10:  # Cap size
                            break
                if len(nodes) > num_roots * 10:
                    break
            frontier = new_frontier
            if not frontier:
                break
        
        # Relabel nodes
        node_list = list(nodes)
        node_map = {old: new for new, old in enumerate(node_list)}
        
        # Build edges
        sub_edges = []
        for s in node_list:
            for d in self.adj.get(s, []):
                if d in node_map:
                    sub_edges.append([node_map[s], node_map[d]])
        
        if len(sub_edges) == 0:
            return torch.empty(2, 0), torch.tensor(node_list), torch.ones(0)
        
        sub_edge_index = torch.tensor(sub_edges, dtype=torch.long).t()
        
        return sub_edge_index, torch.tensor(node_list), torch.ones(len(sub_edges))
    
    def _layer_sample(self, num_roots: int) -> Tuple[Tensor, Tensor, Tensor]:
        """Layer-wise sampling method."""
        # Sample root nodes
        sampled_nodes = np.random.choice(
            self.num_nodes,
            size=num_roots,
            replace=False,
            p=self.prob
        )
        
        sampled_nodes = list(sampled_nodes)
        all_nodes = set(sampled_nodes)
        
        # Sample layer by layer
        for depth in range(self.sample_depth):
            new_nodes = []
            for node in sampled_nodes:
                neighbors = self.adj.get(node, []) + self.rev_adj.get(node, [])
                if len(neighbors) > self.sample_width:
                    idx = np.random.choice(len(neighbors), self.sample_width, replace=False)
                    new_nodes.extend([neighbors[i] for i in idx])
                else:
                    new_nodes.extend(neighbors)
            
            all_nodes.update(new_nodes)
            sampled_nodes = list(set(new_nodes))
        
        # Relabel and build edges
        node_list = list(all_nodes)
        node_map = {old: new for new, old in enumerate(node_list)}
        
        sub_edges = []
        for s in node_list:
            for d in self.adj.get(s, []):
                if d in node_map:
                    sub_edges.append([node_map[s], node_map[d]])
        
        if len(sub_edges) == 0:
            return torch.empty(2, 0), torch.tensor(node_list), torch.ones(0)
        
        sub_edge_index = torch.tensor(sub_edges, dtype=torch.long).t()
        
        return sub_edge_index, torch.tensor(node_list), torch.ones(len(sub_edges))
    
    def __iter__(self):
        """Iterate over batches."""
        num_batches = max(1, self.num_nodes // self.batch_size)
        
        for _ in range(num_batches):
            yield self.sample_subgraph(self.batch_size)


class HashMinSampler:
    """
    Hash-Min Sketch based sampler for distinguishing node neighborhoods.
    
    Efficient for estimating unique node counts and similarity.
    """
    
    def __init__(
        self,
        num_hashes: int = 100,
        num_buckets: int = 10000,
    ):
        self.num_hashes = num_hashes
        self.num_buckets = num_buckets
        self.seeds = np.random.randint(0, 2**31, size=num_hashes)
    
    def fit(self, edge_index: Tensor, num_nodes: int):
        """Fit hash functions to graph."""
        self.num_nodes = num_nodes
        self.edge_index = edge_index
        
        # Build node hash values
        self.node_hashes = []
        for seed in self.seeds:
            np.random.seed(seed)
            self.node_hashes.append(np.random.permutation(num_nodes))
    
    def get_signature(self, nodes: List[int]) -> np.ndarray:
        """Get hash-min signature for a set of nodes."""
        signatures = []
        
        for hashes in self.node_hashes:
            min_hash = hashes[min(nodes)].min()
            signatures.append(min_hash)
        
        return np.array(signatures)
    
    def estimate_size(self, nodes: List[int]) -> int:
        """Estimate the size of a neighborhood."""
        sig = self.get_signature(nodes)
        return int(len(nodes) / (sig.mean() + 1e-8))
    
    def estimate_jaccard(self, nodes1: List[int], nodes2: List[int]) -> float:
        """Estimate Jaccard similarity between two neighborhoods."""
        sig1 = self.get_signature(nodes1)
        sig2 = self.get_signature(nodes2)
        
        return (sig1 == sig2).mean()


class DiffusionSampler:
    """
    Graph diffusion-based sampler.
    
    Uses diffusion kernels (e.g., heat kernel, personalized PageRank)
    to weight neighbors for sampling.
    """
    
    def __init__(
        self,
        edge_index: Tensor,
        num_nodes: int,
        diffusion_type: str = 'ppr',
        alpha: float = 0.15,
        t: int = 3,
    ):
        self.edge_index = edge_index
        self.num_nodes = num_nodes
        self.diffusion_type = diffusion_type
        self.alpha = alpha
        self.t = t
        
        self._build_adjacency()
    
    def _build_adjacency(self):
        """Build adjacency list."""
        src, dst = self.edge_index
        
        self.adj = defaultdict(list)
        for s, d in zip(src.tolist(), dst.tolist()):
            self.adj[s].append(d)
            self.adj[d].append(s)
        
        self.adj = dict(self.adj)
        
        # Compute degrees
        self.degrees = np.zeros(self.num_nodes)
        for i, neighbors in self.adj.items():
            self.degrees[i] = len(neighbors)
    
    def compute_diffusion(self, seed_nodes: List[int]) -> np.ndarray:
        """Compute diffusion scores from seed nodes."""
        scores = np.zeros(self.num_nodes)
        scores[seed_nodes] = 1.0
        
        if self.diffusion_type == 'ppr':
            # Personalized PageRank
            teleport = scores.copy()
            for _ in range(10):  # Power iteration
                new_scores = (1 - self.alpha) * teleport
                for node in range(self.num_nodes):
                    neighbors = self.adj.get(node, [])
                    if neighbors:
                        score = scores[node] / len(neighbors)
                        for nbr in neighbors:
                            new_scores[nbr] += self.alpha * score
                scores = new_scores
        
        elif self.diffusion_type == 'heat':
            # Heat kernel
            adj_matrix = np.zeros((self.num_nodes, self.num_nodes))
            for s, neighbors in self.adj.items():
                for d in neighbors:
                    adj_matrix[s, d] = 1.0 / np.sqrt(self.degrees[s] * self.degrees[d] + 1e-8)
            
            # Heat diffusion
            heat = np.zeros((self.num_nodes, self.t + 1))
            heat[seed_nodes, 0] = 1.0
            
            for step in range(self.t):
                heat[:, step + 1] = adj_matrix @ heat[:, step]
            
            scores = heat[:, -1]
        
        return scores
    
    def sample(self, seed_nodes: Tensor, num_samples: int) -> List[int]:
        """Sample neighbors based on diffusion scores."""
        scores = self.compute_diffusion(seed_nodes.tolist())
        
        # Normalize scores
        probs = scores / (scores.sum() + 1e-8)
        
        # Sample
        sampled = np.random.choice(self.num_nodes, size=num_samples, replace=False, p=probs)
        
        return sampled.tolist()
