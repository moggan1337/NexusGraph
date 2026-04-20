"""
Neighbor Sampling Strategies
=============================
Implements various neighbor sampling methods for efficient mini-batch training.
"""

from __future__ import annotations
import torch
import torch.nn as nn
from torch import Tensor
from typing import List, Optional, Tuple, Dict, Callable
import numpy as np
from collections import defaultdict


class NeighborSampler:
    """
    Neighbor Sampler for mini-batch graph neural network training.
    
    Samples fixed-size neighborhoods for each node, enabling efficient
    computation on large-scale graphs.
    
    Args:
        edge_index: Edge connectivity (2 x num_edges)
        sizes: Number of neighbors to sample at each hop
        num_nodes: Number of nodes in the graph
        replace: Whether to sample with replacement
    """
    
    def __init__(
        self,
        edge_index: Tensor,
        sizes: List[int],
        num_nodes: Optional[int] = None,
        replace: bool = False,
    ):
        self.edge_index = edge_index
        self.num_nodes = num_nodes or int(edge_index.max()) + 1
        self.sizes = sizes
        self.replace = replace
        
        # Build adjacency list
        self._build_adjacency_list()
    
    def _build_adjacency_list(self):
        """Build adjacency list from edge index."""
        src, dst = self.edge_index
        
        self.adj_dict = defaultdict(list)
        self.rev_adj_dict = defaultdict(list)
        
        for s, d in zip(src.tolist(), dst.tolist()):
            self.adj_dict[s].append(d)
            self.rev_adj_dict[d].append(s)
        
        # Convert to lists
        self.adj_dict = dict(self.adj_dict)
        self.rev_adj_dict = dict(self.rev_adj_dict)
        
        # Ensure all nodes have entries
        for i in range(self.num_nodes):
            if i not in self.adj_dict:
                self.adj_dict[i] = []
            if i not in self.rev_adj_dict:
                self.rev_adj_dict[i] = []
    
    def sample(self, seed_nodes: Tensor) -> List[Tuple[Tensor, Tensor, Tensor, Tensor]]:
        """
        Sample neighborhoods for seed nodes.
        
        Args:
            seed_nodes: Seed node indices (batch_size,)
            
        Returns:
            List of (edge_index, edge_weight, node_idx, batch_size) tuples per layer
        """
        batch_size = len(seed_nodes)
        node_ids = seed_nodes.clone()
        
        sampled_data = []
        
        for i, size in enumerate(self.sizes):
            # Get all neighbors of current nodes
            all_neighbors = []
            for node in node_ids.tolist():
                neighbors = self.adj_dict.get(node, []) + self.rev_adj_dict.get(node, [])
                all_neighbors.extend(neighbors)
            
            if len(all_neighbors) == 0:
                # No neighbors - return empty
                edge_index = torch.empty(2, 0, dtype=torch.long, device=seed_nodes.device)
                sampled_data.append((edge_index, torch.empty(0), node_ids, batch_size))
                continue
            
            all_neighbors = list(set(all_neighbors))  # Unique neighbors
            
            # Sample neighbors
            if len(all_neighbors) > size:
                if self.replace:
                    indices = torch.randint(len(all_neighbors), (size,), device=seed_nodes.device)
                else:
                    indices = torch.randperm(len(all_neighbors))[:size]
                sampled_neighbors = torch.tensor(all_neighbors, device=seed_nodes.device)[indices]
            else:
                sampled_neighbors = torch.tensor(all_neighbors, device=seed_nodes.device)
            
            # Create edges between seed nodes and sampled neighbors
            edge_list = []
            for i, node in enumerate(node_ids.tolist()):
                for neighbor in sampled_neighbors.tolist():
                    edge_list.append([node, neighbor])
                    edge_list.append([neighbor, node])
            
            if len(edge_list) > 0:
                edge_index = torch.tensor(edge_list, dtype=torch.long, device=seed_nodes.device).t()
            else:
                edge_index = torch.empty(2, 0, dtype=torch.long, device=seed_nodes.device)
            
            # Update node IDs for next hop
            unique_nodes = torch.unique(torch.cat([node_ids, sampled_neighbors]))
            node_ids = sampled_neighbors
            
            sampled_data.append((
                edge_index,
                torch.ones(edge_index.shape[1], device=seed_nodes.device),
                node_ids,
                batch_size
            ))
        
        return sampled_data
    
    def sample_bipartite(
        self,
        seed_nodes: Tensor,
        src_nodes: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Sample bipartite subgraph for link prediction.
        
        Args:
            seed_nodes: Target node indices
            src_nodes: Source node indices (for heterogeneous graphs)
            
        Returns:
            Tuple of (row_ptr, col, edge_attr)
        """
        if src_nodes is None:
            src_nodes = seed_nodes
        
        # Sample neighbors for source nodes
        src_neighbors = []
        for node in src_nodes.tolist():
            neighbors = self.adj_dict.get(node, []) + self.rev_adj_dict.get(node, [])
            if len(neighbors) > self.sizes[0]:
                indices = torch.randperm(len(neighbors))[:self.sizes[0]]
                src_neighbors.append([neighbors[i] for i in indices.tolist()])
            else:
                src_neighbors.append(neighbors)
        
        return src_neighbors
    
    def __repr__(self) -> str:
        return f"NeighborSampler(sizes={self.sizes})"


class NeighborCollapser:
    """
    Collapses sampled subgraphs into batch format.
    
    Used to combine multiple mini-batches into a single computation.
    """
    
    @staticmethod
    def collapse(
        x: Tensor,
        edge_index: Tensor,
        node_idx: Tensor,
        batch: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Collapse node features and edges into batch format.
        
        Args:
            x: Node features (num_nodes_in_batch x feature_dim)
            edge_index: Edge connectivity
            node_idx: Node indices mapping to original graph
            batch: Batch assignment vector
            
        Returns:
            Tuple of (batch_x, batch_edge_index, batch_assignment)
        """
        num_nodes = x.shape[0]
        
        if batch is None:
            batch = torch.zeros(num_nodes, dtype=torch.long, device=x.device)
        
        return x, edge_index, batch
    
    @staticmethod
    def unbatch(
        batch_x: Tensor,
        batch_edge_index: Tensor,
        batch_assignment: Tensor,
    ) -> List[Tuple[Tensor, Tensor, Tensor]]:
        """
        Split batch back into individual graphs.
        
        Args:
            batch_x: Batched node features
            batch_edge_index: Batched edge connectivity
            batch_assignment: Batch assignment for each node
            
        Returns:
            List of (x, edge_index, batch) tuples
        """
        num_batches = batch_assignment.max().item() + 1
        graphs = []
        
        for b in range(num_batches):
            mask = batch_assignment == b
            nodes = torch.where(mask)[0]
            
            x = batch_x[mask]
            
            # Filter edges to this batch
            src, dst = batch_edge_index
            edge_mask = mask[src] & mask[dst]
            local_src = torch.searchsorted(nodes, src[edge_mask])
            local_dst = torch.searchsorted(nodes, dst[edge_mask])
            edge_index = torch.stack([local_src, local_dst])
            
            graphs.append((x, edge_index, b * torch.ones(len(x), dtype=torch.long)))
        
        return graphs


class SelectiveNeighborSampler:
    """
    Sampler that selects neighbors based on feature similarity or edge weights.
    
    Args:
        edge_index: Edge connectivity
        edge_weight: Optional edge weights
        node_features: Optional node features for similarity
        sizes: Number of neighbors to sample per layer
        method: Selection method ('weight', 'similarity', 'degree')
    """
    
    def __init__(
        self,
        edge_index: Tensor,
        sizes: List[int],
        edge_weight: Optional[Tensor] = None,
        node_features: Optional[Tensor] = None,
        method: str = "weight",
    ):
        self.edge_index = edge_index
        self.sizes = sizes
        self.edge_weight = edge_weight
        self.node_features = node_features
        self.method = method
        
        self._build_adjacency()
    
    def _build_adjacency(self):
        """Build adjacency list with weights."""
        src, dst = self.edge_index
        
        self.adj = defaultdict(list)
        for i, (s, d) in enumerate(zip(src.tolist(), dst.tolist())):
            weight = self.edge_weight[i].item() if self.edge_weight is not None else 1.0
            self.adj[s].append((d, weight))
            self.adj[d].append((s, weight))
    
    def sample(self, seed_nodes: Tensor) -> List[Tuple[Tensor, Tensor]]:
        """Sample neighbors using selected method."""
        results = []
        current_nodes = seed_nodes
        
        for size in self.sizes:
            neighbors = []
            weights = []
            
            for node in current_nodes.tolist():
                nbrs = self.adj.get(node, [])
                
                if len(nbrs) == 0:
                    continue
                
                if self.method == "weight":
                    # Sample based on edge weights
                    nbr_list, w_list = zip(*nbrs)
                    probs = np.array(w_list) / sum(w_list)
                    idx = np.random.choice(len(nbr_list), min(size, len(nbr_list)), p=probs)
                    neighbors.extend([nbr_list[i] for i in idx])
                    weights.extend([w_list[i] for i in idx])
                
                elif self.method == "degree":
                    # Sample based on degree (preferential attachment)
                    degs = [len(self.adj.get(n, [])) for n, _ in nbrs]
                    probs = np.array(degs) / sum(degs)
                    nbr_list = [n for n, _ in nbrs]
                    idx = np.random.choice(len(nbr_list), min(size, len(nbr_list)), p=probs)
                    neighbors.extend([nbr_list[i] for i in idx])
                    weights.extend([1.0] * len(idx))
                
                elif self.method == "similarity" and self.node_features is not None:
                    # Sample based on feature similarity
                    node_feat = self.node_features[node]
                    nbr_list = [n for n, _ in nbrs]
                    nbr_feats = self.node_features[nbr_list]
                    sims = torch.cosine_similarity(node_feat.unsqueeze(0), nbr_feats)
                    probs = torch.softmax(sims, dim=0).numpy()
                    idx = np.random.choice(len(nbr_list), min(size, len(nbr_list)), p=probs)
                    neighbors.extend([nbr_list[i] for i in idx])
                    weights.extend([1.0] * len(idx))
            
            if len(neighbors) == 0:
                results.append((torch.empty(2, 0), torch.empty(0)))
                continue
            
            unique_neighbors = list(set(neighbors))
            
            # Create edge index
            edges = []
            for node in current_nodes.tolist():
                for nbr in neighbors:
                    if nbr in unique_neighbors:
                        edges.append([node, nbr])
            
            edge_index = torch.tensor(edges, dtype=torch.long).t()
            edge_weight = torch.tensor(weights, dtype=torch.float)
            
            results.append((edge_index, edge_weight))
            current_nodes = torch.tensor(unique_neighbors)
        
        return results


class ClusterSampler:
    """
    Graph clustering-based sampler.
    
    Samples subgraphs by clustering nodes and sampling entire clusters.
    """
    
    def __init__(
        self,
        edge_index: Tensor,
        num_nodes: int,
        cluster_size: int = 50,
        num_clusters: int = 10,
    ):
        self.edge_index = edge_index
        self.num_nodes = num_nodes
        self.cluster_size = cluster_size
        self.num_clusters = num_clusters
        
        self._build_adjacency()
    
    def _build_adjacency(self):
        """Build adjacency list."""
        src, dst = self.edge_index
        self.adj = defaultdict(set)
        for s, d in zip(src.tolist(), dst.tolist()):
            self.adj[s].add(d)
            self.adj[d].add(s)
    
    def cluster(self) -> List[List[int]]:
        """Perform simple clustering using BFS."""
        assigned = [False] * self.num_nodes
        clusters = []
        
        while len(clusters) < self.num_clusters and not all(assigned):
            # Start from unassigned node
            start = assigned.index(False) if False in assigned else None
            if start is None:
                break
            
            # BFS to form cluster
            cluster = [start]
            queue = [start]
            assigned[start] = True
            
            while queue and len(cluster) < self.cluster_size:
                node = queue.pop(0)
                for neighbor in self.adj[node]:
                    if not assigned[neighbor]:
                        assigned[neighbor] = True
                        cluster.append(neighbor)
                        if len(cluster) < self.cluster_size:
                            queue.append(neighbor)
            
            clusters.append(cluster)
        
        return clusters
    
    def sample(self, seed_nodes: Tensor) -> Tuple[Tensor, Tensor]:
        """Sample clusters containing seed nodes."""
        clusters = self.cluster()
        
        # Find which clusters contain seed nodes
        selected_nodes = set()
        for node in seed_nodes.tolist():
            for cluster in clusters:
                if node in cluster:
                    selected_nodes.update(cluster)
                    break
        
        selected_nodes = list(selected_nodes)
        node_map = {old: new for new, old in enumerate(selected_nodes)}
        
        # Create subgraph
        src, dst = self.edge_index
        mask = torch.zeros(self.num_nodes, dtype=torch.bool)
        mask[selected_nodes] = True
        
        edge_mask = mask[src] & mask[dst]
        sub_src = src[edge_mask]
        sub_dst = dst[edge_mask]
        
        edge_index = torch.stack([
            torch.tensor([node_map[s.item()] for s in sub_src]),
            torch.tensor([node_map[d.item()] for d in sub_dst])
        ])
        
        return edge_index, torch.tensor(selected_nodes)
