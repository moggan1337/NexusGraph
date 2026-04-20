"""
Random Walk Sampling Strategies
================================
Implements various random walk-based sampling methods for graphs.
"""

from __future__ import annotations
import torch
import numpy as np
from torch import Tensor
from typing import List, Optional, Tuple, Callable
from collections import defaultdict
import random


class RandomWalkSampler:
    """
    Random Walk Sampler for graph neural networks.
    
    Performs random walks to sample subgraph structures.
    
    Args:
        edge_index: Edge connectivity (2 x num_edges)
        num_nodes: Number of nodes in the graph
        walk_length: Length of each random walk
        num_walks: Number of walks per node
        p: Return parameter (probability of returning)
        q: In-out parameter (probability of exploring)
    """
    
    def __init__(
        self,
        edge_index: Tensor,
        num_nodes: Optional[int] = None,
        walk_length: int = 80,
        num_walks: int = 10,
        p: float = 1.0,
        q: float = 1.0,
        random_state: Optional[int] = None,
    ):
        self.edge_index = edge_index
        self.num_nodes = num_nodes or int(edge_index.max()) + 1
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.p = p
        self.q = q
        
        if random_state is not None:
            np.random.seed(random_state)
            random.seed(random_state)
        
        self._build_adjacency()
    
    def _build_adjacency(self):
        """Build adjacency list."""
        src, dst = self.edge_index
        
        self.adj = defaultdict(list)
        for s, d in zip(src.tolist(), dst.tolist()):
            self.adj[s].append(d)
        
        self.adj = dict(self.adj)
        
        # Add missing nodes
        for i in range(self.num_nodes):
            if i not in self.adj:
                self.adj[i] = []
    
    def sample(self, seed_nodes: Tensor) -> List[List[int]]:
        """
        Perform random walks starting from seed nodes.
        
        Args:
            seed_nodes: Starting node indices
            
        Returns:
            List of random walks (each walk is a list of node indices)
        """
        walks = []
        
        for _ in range(self.num_walks):
            for node in seed_nodes.tolist():
                walk = [node]
                current = node
                
                for _ in range(self.walk_length - 1):
                    neighbors = self.adj.get(current, [])
                    if len(neighbors) == 0:
                        break
                    
                    # Node2Vec-style transition probabilities
                    if self.p == 1.0 and self.q == 1.0:
                        # Standard random walk
                        next_node = random.choice(neighbors)
                    else:
                        next_node = self._node2vec_walk(walk, current, neighbors)
                    
                    walk.append(next_node)
                    current = next_node
                
                walks.append(walk)
        
        return walks
    
    def _node2vec_walk(self, walk: List[int], current: int, neighbors: List[int]) -> int:
        """
        Node2Vec-style transition probabilities.
        
        Computes unnormalized transition probabilities based on:
        - p: return parameter (higher = less likely to go back)
        - q: in-out parameter (higher = less likely to explore outward)
        """
        if len(walk) < 2:
            return random.choice(neighbors)
        
        prev = walk[-2]
        
        # Compute transition probabilities
        probs = []
        for neighbor in neighbors:
            if neighbor == prev:
                # Return to previous node
                prob = 1.0 / self.p
            elif neighbor in self.adj.get(prev, []):
                # Explore (neighbor of previous)
                prob = 1.0
            else:
                # Far away (not connected to previous)
                prob = 1.0 / self.q
            
            probs.append(prob)
        
        # Normalize and sample
        total = sum(probs)
        probs = [p / total for p in probs]
        
        return np.random.choice(neighbors, p=probs)
    
    def get_walk_context(
        self,
        walks: List[List[int]],
        window_size: int = 5,
    ) -> List[Tuple[int, int]]:
        """
        Extract node pairs from walks using skip-gram context window.
        
        Args:
            walks: List of random walks
            window_size: Context window size
            
        Returns:
            List of (center, context) node pairs
        """
        pairs = []
        
        for walk in walks:
            for i, center in enumerate(walk):
                # Get context within window
                start = max(0, i - window_size)
                end = min(len(walk), i + window_size + 1)
                
                for j in range(start, end):
                    if i != j:
                        pairs.append((center, walk[j]))
        
        return pairs
    
    def __repr__(self) -> str:
        return f"RandomWalkSampler(walk_length={self.walk_length}, num_walks={self.num_walks}, p={self.p}, q={self.q})"


class TemporalRandomWalk:
    """
    Temporal Random Walk sampler for temporal graphs.
    
    Samples walks that respect temporal ordering.
    
    Args:
        edge_index: Edge connectivity
        edge_time: Timestamps for each edge
        num_nodes: Number of nodes
        walk_length: Length of each walk
        window_size: Maximum time difference for valid transitions
    """
    
    def __init__(
        self,
        edge_index: Tensor,
        edge_time: Tensor,
        num_nodes: Optional[int] = None,
        walk_length: int = 80,
        window_size: float = float('inf'),
    ):
        self.edge_index = edge_index
        self.edge_time = edge_time
        self.num_nodes = num_nodes or int(edge_index.max()) + 1
        self.walk_length = walk_length
        self.window_size = window_size
        
        self._build_temporal_adjacency()
    
    def _build_temporal_adjacency(self):
        """Build adjacency list sorted by time."""
        src, dst = self.edge_index
        time = self.edge_time
        
        # Sort edges by time
        sorted_indices = torch.argsort(time)
        sorted_src = src[sorted_indices]
        sorted_dst = dst[sorted_indices]
        sorted_time = time[sorted_indices]
        
        # Build temporal adjacency
        self.temporal_adj = defaultdict(list)
        
        for i in range(len(sorted_src)):
            s, d, t = sorted_src[i].item(), sorted_dst[i].item(), sorted_time[i].item()
            self.temporal_adj[s].append((d, t))
        
        # Sort by time
        for node in self.temporal_adj:
            self.temporal_adj[node] = sorted(self.temporal_adj[node], key=lambda x: x[1])
    
    def sample(self, seed_nodes: Tensor) -> List[List[Tuple[int, float]]]:
        """
        Perform temporal random walks.
        
        Args:
            seed_nodes: Starting node indices
            
        Returns:
            List of temporal walks (list of (node, time) tuples)
        """
        walks = []
        
        for node in seed_nodes.tolist():
            walk = [(node, 0.0)]  # Start time
            current = node
            current_time = 0.0
            
            for _ in range(self.walk_length - 1):
                neighbors = self.temporal_adj.get(current, [])
                
                # Filter by temporal window
                valid_neighbors = [
                    (n, t) for n, t in neighbors
                    if t >= current_time and (t - current_time) <= self.window_size
                ]
                
                if len(valid_neighbors) == 0:
                    break
                
                # Sample uniformly
                next_node, next_time = random.choice(valid_neighbors)
                walk.append((next_node, next_time))
                current = next_node
                current_time = next_time
            
            walks.append(walk)
        
        return walks


class MetapathRandomWalker:
    """
    Metapath-based Random Walker for heterogeneous graphs.
    
    Walks according to a predefined metapath schema.
    
    Args:
        edge_index_dict: Dictionary of edge indices by edge type
        metapath: List of edge types to follow
    """
    
    def __init__(
        self,
        edge_index_dict: dict,
        metapath: List[Tuple[str, str, str]],
        num_walks: int = 10,
        walk_length: int = 80,
    ):
        self.edge_index_dict = edge_index_dict
        self.metapath = metapath
        self.num_walks = num_walks
        self.walk_length = walk_length
        
        self._build_adjacency()
    
    def _build_adjacency(self):
        """Build adjacency for each edge type."""
        self.adj = {}
        
        for edge_type, edge_index in self.edge_index_dict.items():
            src_type, rel_type, dst_type = edge_type
            src, dst = edge_index
            
            if edge_type not in self.adj:
                self.adj[edge_type] = defaultdict(list)
            
            for s, d in zip(src.tolist(), dst.tolist()):
                self.adj[edge_type][s].append(d)
    
    def sample(
        self,
        seed_nodes: List[int],
        start_type: str,
    ) -> List[List[Tuple[int, str]]]:
        """
        Perform metapath-guided random walks.
        
        Args:
            seed_nodes: Starting node indices
            start_type: Node type of seed nodes
            
        Returns:
            List of walks (node, type) pairs
        """
        src_type = start_type
        walks = []
        
        for _ in range(self.num_walks):
            for node in seed_nodes:
                walk = [(node, src_type)]
                current_node = node
                
                for rel_type in self.metapath:
                    # Find edge type matching current source type
                    edge_type = None
                    for et in self.adj:
                        if et[0] == src_type:
                            edge_type = et
                            break
                    
                    if edge_type is None or current_node not in self.adj[edge_type]:
                        break
                    
                    neighbors = self.adj[edge_type][current_node]
                    if len(neighbors) == 0:
                        break
                    
                    current_node = random.choice(neighbors)
                    walk.append((current_node, edge_type[2]))
                    src_type = edge_type[2]
                
                walks.append(walk)
        
        return walks


class LazyRandomWalkSampler:
    """
    Lazy Random Walk sampler.
    
    At each step, has probability of staying at current node instead of moving.
    """
    
    def __init__(
        self,
        edge_index: Tensor,
        num_nodes: Optional[int] = None,
        walk_length: int = 80,
        return_prob: float = 0.5,
    ):
        self.edge_index = edge_index
        self.num_nodes = num_nodes or int(edge_index.max()) + 1
        self.walk_length = walk_length
        self.return_prob = return_prob
        
        self._build_adjacency()
    
    def _build_adjacency(self):
        """Build adjacency list with uniform transition probabilities."""
        src, dst = self.edge_index
        
        self.adj = defaultdict(list)
        for s, d in zip(src.tolist(), dst.tolist()):
            self.adj[s].append(d)
        
        self.adj = dict(self.adj)
    
    def sample(self, seed_nodes: Tensor) -> List[List[int]]:
        """Perform lazy random walks."""
        walks = []
        
        for node in seed_nodes.tolist():
            walk = [node]
            current = node
            
            for _ in range(self.walk_length - 1):
                # Decide whether to stay or move
                if random.random() < self.return_prob:
                    walk.append(current)
                    continue
                
                neighbors = self.adj.get(current, [])
                if len(neighbors) == 0:
                    walk.append(current)
                    continue
                
                current = random.choice(neighbors)
                walk.append(current)
            
            walks.append(walk)
        
        return walks


class EnsembleSampler:
    """
    Ensemble sampler combining multiple sampling strategies.
    
    Args:
        samplers: List of sampler instances
        weights: Sampling weights for each sampler
    """
    
    def __init__(
        self,
        samplers: List,
        weights: Optional[List[float]] = None,
    ):
        self.samplers = samplers
        self.weights = weights or [1.0 / len(samplers)] * len(samplers)
        
        # Normalize weights
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]
    
    def sample(self, seed_nodes: Tensor) -> List:
        """Sample using weighted combination of samplers."""
        # Select sampler based on weights
        sampler = np.random.choice(self.samplers, p=self.weights)
        return sampler.sample(seed_nodes)
    
    def __repr__(self) -> str:
        return f"EnsembleSampler(samplers={len(self.samplers)})"
