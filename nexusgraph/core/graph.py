"""
Graph Data Structures for NexusGraph
====================================
Implements efficient graph representations including adjacency lists,
sparse matrices, and support for homogeneous/heterogeneous graphs.
"""

from __future__ import annotations
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Callable, Any
from dataclasses import dataclass, field
from collections import defaultdict
import scipy.sparse as sp
import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class Graph:
    """
    Homogeneous graph data structure.
    
    Attributes:
        num_nodes: Number of nodes in the graph
        num_edges: Number of edges in the graph
        node_features: Node feature matrix (num_nodes x feature_dim)
        edge_index: Edge connectivity (2 x num_edges)
        edge_features: Optional edge features (num_edges x feature_dim)
        node_labels: Optional node labels (num_nodes,)
        node_ids: Optional node identifiers
        adj_matrix: Cached adjacency matrix
    """
    num_nodes: int
    num_edges: int = 0
    node_features: Optional[Tensor] = None
    edge_index: Optional[Tensor] = None
    edge_features: Optional[Tensor] = None
    node_labels: Optional[Tensor] = None
    node_ids: Optional[List[Any]] = None
    _adj_matrix: Optional[sp.spmatrix] = field(default=None, repr=False)
    _adj_list: Optional[Dict[int, List[int]]] = field(default=None, repr=False)
    _degree: Optional[Tensor] = field(default=None, repr=False)
    
    def __post_init__(self):
        if self.node_ids is None:
            self.node_ids = list(range(self.num_nodes))
        if self.edge_index is not None:
            self.num_edges = self.edge_index.shape[1]
    
    def adjacency_matrix(self, normalized: bool = False, self_loops: bool = True) -> sp.spmatrix:
        """
        Get adjacency matrix in sparse format.
        
        Args:
            normalized: Whether to apply row normalization (D^-1 A)
            self_loops: Whether to add self-loops
            
        Returns:
            Sparse adjacency matrix
        """
        if self._adj_matrix is not None and not normalized:
            return self._adj_matrix
            
        if self.edge_index is None:
            return sp.csr_matrix((self.num_nodes, self.num_nodes))
        
        src, dst = self.edge_index.numpy()
        size = self.num_nodes
        
        if self_loops:
            src = np.concatenate([src, np.arange(size)])
            dst = np.concatenate([dst, np.arange(size)])
        
        data = np.ones(len(src))
        adj = sp.csr_matrix((data, (src, dst)), shape=(size, size))
        
        if normalized:
            degrees = np.array(adj.sum(axis=1)).flatten()
            degrees[degrees == 0] = 1  # Avoid division by zero
            d_inv_sqrt = np.power(degrees, -0.5)
            d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
            adj = d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt
        
        self._adj_matrix = adj
        return adj
    
    def adjacency_list(self) -> Dict[int, List[int]]:
        """Get adjacency list representation."""
        if self._adj_list is not None:
            return self._adj_list
            
        adj_list = defaultdict(list)
        if self.edge_index is not None:
            src, dst = self.edge_index.numpy()
            for s, d in zip(src, dst):
                adj_list[s].append(d)
                adj_list[d].append(s)  # Undirected
        
        self._adj_list = dict(adj_list)
        return self._adj_list
    
    def degree(self, node_idx: Optional[Tensor] = None) -> Tensor:
        """
        Compute node degrees.
        
        Args:
            node_idx: Optional node indices to compute degree for
            
        Returns:
            Degree tensor
        """
        if self._degree is None:
            adj = self.adjacency_matrix(normalized=False, self_loops=False)
            self._degree = torch.tensor(adj.sum(axis=1).flatten(), dtype=torch.long)
        
        if node_idx is None:
            return self._degree
        return self._degree[node_idx]
    
    def laplacian(self, normalized: bool = True) -> sp.spmatrix:
        """
        Compute graph Laplacian.
        
        Args:
            normalized: Whether to use normalized Laplacian
            
        Returns:
            Sparse Laplacian matrix
        """
        adj = self.adjacency_matrix(normalized=False, self_loops=True)
        
        if normalized:
            degrees = np.array(adj.sum(axis=1)).flatten()
            degrees[degrees == 0] = 1
            d_inv_sqrt = np.power(degrees, -0.5)
            d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
            laplacian = sp.eye(self.num_nodes) - d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt
        else:
            d = sp.diags(adj.sum(axis=1).flatten())
            laplacian = d - adj
            
        return laplacian
    
    def normalized_adjacency(self) -> Tensor:
        """Get normalized adjacency matrix as dense tensor."""
        adj = self.adjacency_matrix(normalized=True, self_loops=True)
        return torch.from_numpy(adj.toarray()).float()
    
    def subgraph(self, nodes: Tensor, relabel: bool = True) -> 'Graph':
        """
        Extract subgraph containing specified nodes.
        
        Args:
            nodes: Node indices to include
            relabel: Whether to relabel nodes to 0-based indices
            
        Returns:
            Subgraph
        """
        nodes = nodes.numpy() if isinstance(nodes, Tensor) else np.array(nodes)
        node_set = set(nodes)
        
        # Find edges within subgraph
        if self.edge_index is not None:
            src, dst = self.edge_index.numpy()
            mask = np.isin(src, nodes) & np.isin(dst, nodes)
            sub_edges = self.edge_index[:, mask]
            
            if relabel:
                node_map = {old: new for new, old in enumerate(nodes)}
                src_mapped = np.array([node_map.get(int(s), -1) for s in sub_edges[0]])
                dst_mapped = np.array([node_map.get(int(d), -1) for d in sub_edges[1]])
                sub_edges = torch.tensor([src_mapped, dst_mapped])
        else:
            sub_edges = None
        
        # Extract node features
        if self.node_features is not None:
            sub_features = self.node_features[nodes]
        else:
            sub_features = None
        
        # Extract labels
        if self.node_labels is not None:
            sub_labels = self.node_labels[nodes]
        else:
            sub_labels = None
        
        return Graph(
            num_nodes=len(nodes),
            num_edges=sub_edges.shape[1] if sub_edges is not None else 0,
            node_features=sub_features,
            edge_index=sub_edges,
            edge_features=self.edge_features,
            node_labels=sub_labels,
            node_ids=[self.node_ids[i] for i in nodes] if self.node_ids else None
        )
    
    def add_self_loops(self, fill_value: float = 1.0) -> 'Graph':
        """Add self-loops to all nodes."""
        if self.edge_index is None:
            edge_index = torch.arange(self.num_nodes).unsqueeze(0).repeat(2, 1)
        else:
            src, dst = self.edge_index
            self_loop_src = torch.arange(self.num_nodes)
            self_loop_dst = torch.arange(self.num_nodes)
            edge_index = torch.cat([
                self.edge_index,
                torch.stack([self_loop_src, self_loop_dst], dim=0)
            ], dim=1)
        
        return Graph(
            num_nodes=self.num_nodes,
            num_edges=edge_index.shape[1],
            node_features=self.node_features,
            edge_index=edge_index,
            edge_features=self.edge_features,
            node_labels=self.node_labels,
            node_ids=self.node_ids
        )
    
    def to(self, device: torch.device) -> 'Graph':
        """Move graph to specified device."""
        return Graph(
            num_nodes=self.num_nodes,
            num_edges=self.num_edges,
            node_features=self.node_features.to(device) if self.node_features is not None else None,
            edge_index=self.edge_index.to(device) if self.edge_index is not None else None,
            edge_features=self.edge_features.to(device) if self.edge_features is not None else None,
            node_labels=self.node_labels.to(device) if self.node_labels is not None else None,
            node_ids=self.node_ids
        )
    
    def cpu(self) -> 'Graph':
        """Move graph to CPU."""
        return self.to(torch.device('cpu'))
    
    @classmethod
    def from_numpy(cls, adj_matrix: sp.spmatrix, 
                   node_features: Optional[np.ndarray] = None,
                   node_labels: Optional[np.ndarray] = None) -> 'Graph':
        """
        Create graph from scipy sparse adjacency matrix.
        
        Args:
            adj_matrix: Sparse adjacency matrix
            node_features: Optional node feature matrix
            node_labels: Optional node labels
            
        Returns:
            Graph instance
        """
        adj_coo = adj_matrix.tocoo()
        edge_index = torch.tensor([adj_coo.row, adj_coo.col], dtype=torch.long)
        
        return cls(
            num_nodes=adj_matrix.shape[0],
            num_edges=len(adj_coo.row),
            node_features=torch.from_numpy(node_features).float() if node_features is not None else None,
            edge_index=edge_index,
            node_labels=torch.from_numpy(node_labels).long() if node_labels is not None else None
        )
    
    def __repr__(self) -> str:
        return f"Graph(num_nodes={self.num_nodes}, num_edges={self.num_edges})"


@dataclass
class HeteroGraph:
    """
    Heterogeneous graph data structure supporting multiple node and edge types.
    
    Attributes:
        num_nodes_dict: Dictionary mapping node types to number of nodes
        num_edges_dict: Dictionary mapping edge types to number of edges
        node_features_dict: Dictionary mapping node types to feature tensors
        edge_index_dict: Dictionary mapping edge types to edge index tensors
        edge_features_dict: Dictionary mapping edge types to edge features
    """
    num_nodes_dict: Dict[str, int]
    num_edges_dict: Dict[str, int] = field(default_factory=dict)
    node_features_dict: Dict[str, Tensor] = field(default_factory=dict)
    edge_index_dict: Dict[Tuple[str, str, str], Tensor] = field(default_factory=dict)
    edge_features_dict: Dict[Tuple[str, str, str], Tensor] = field(default_factory=dict)
    _adj_dict: Dict[Tuple[str, str, str], sp.spmatrix] = field(default_factory=dict, repr=False)
    
    RELATION_TYPES = {'node_type', 'relation_type'}
    
    def __post_init__(self):
        # Infer edge types from edge_index_dict keys
        for edge_type in self.edge_index_dict.keys():
            if len(edge_type) == 3:
                src_type, rel_type, dst_type = edge_type
                self.num_edges_dict[edge_type] = self.edge_index_dict[edge_type].shape[1]
    
    def node_types(self) -> List[str]:
        """Get list of node types."""
        return list(self.num_nodes_dict.keys())
    
    def relation_types(self) -> List[Tuple[str, str, str]]:
        """Get list of relation types (triplets)."""
        return list(self.edge_index_dict.keys())
    
    def adjacency_matrix(self, edge_type: Tuple[str, str, str], 
                        normalized: bool = False) -> sp.spmatrix:
        """Get adjacency matrix for specific edge type."""
        if edge_type in self._adj_dict and not normalized:
            return self._adj_dict[edge_type]
        
        if edge_type not in self.edge_index_dict:
            src_type, rel_type, dst_type = edge_type
            return sp.csr_matrix((self.num_nodes_dict[src_type], 
                                   self.num_nodes_dict[dst_type]))
        
        src, dst = self.edge_index_dict[edge_type].numpy()
        src_type, rel_type, dst_type = edge_type
        size = (self.num_nodes_dict[src_type], self.num_nodes_dict[dst_type])
        
        data = np.ones(len(src))
        adj = sp.csr_matrix((data, (src, dst)), shape=size)
        
        if normalized:
            degrees = np.array(adj.sum(axis=1)).flatten()
            degrees[degrees == 0] = 1
            d_inv_sqrt = np.power(degrees, -0.5)
            d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
            adj = d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt
        
        self._adj_dict[edge_type] = adj
        return adj
    
    def get_neighbors(self, node_id: int, node_type: str, 
                     edge_type: Optional[Tuple[str, str, str]] = None) -> List[int]:
        """
        Get neighbors of a node.
        
        Args:
            node_id: Node index
            node_type: Type of the node
            edge_type: Specific edge type to consider (None for all)
            
        Returns:
            List of neighbor node indices
        """
        neighbors = []
        
        if edge_type is not None:
            edge_types = [edge_type]
        else:
            edge_types = self.relation_types()
        
        for et in edge_types:
            src_type, rel_type, dst_type = et
            if src_type == node_type:
                adj = self.adjacency_matrix(et)
                col_view = adj.getcol(node_id)
                neighbors.extend(col_view.indices.tolist())
            if dst_type == node_type:
                adj = self.adjacency_matrix(et).T
                col_view = adj.getcol(node_id)
                neighbors.extend(col_view.indices.tolist())
        
        return list(set(neighbors))
    
    def to(self, device: torch.device) -> 'HeteroGraph':
        """Move graph to specified device."""
        new_node_features = {}
        for k, v in self.node_features_dict.items():
            new_node_features[k] = v.to(device) if v is not None else None
        
        new_edge_index = {}
        for k, v in self.edge_index_dict.items():
            new_edge_index[k] = v.to(device)
        
        new_edge_features = {}
        for k, v in self.edge_features_dict.items():
            new_edge_features[k] = v.to(device) if v is not None else None
        
        return HeteroGraph(
            num_nodes_dict=self.num_nodes_dict,
            num_edges_dict=self.num_edges_dict,
            node_features_dict=new_node_features,
            edge_index_dict=new_edge_index,
            edge_features_dict=new_edge_features
        )
    
    def __repr__(self) -> str:
        node_info = ", ".join([f"{k}: {v}" for k, v in self.num_nodes_dict.items()])
        return f"HeteroGraph(nodes={{{node_info}}})"


class AdjacencyList:
    """
    Efficient adjacency list implementation for dynamic graphs.
    Supports addition/removal of nodes and edges.
    """
    
    def __init__(self, directed: bool = False):
        self.directed = directed
        self._adj: Dict[int, Dict[int, float]] = defaultdict(dict)
        self._reverse_adj: Dict[int, Dict[int, float]] = defaultdict(dict) if directed else None
        self.num_nodes = 0
        self.num_edges = 0
    
    def add_node(self, node_id: int, features: Optional[Tensor] = None):
        """Add a node to the graph."""
        if node_id not in self._adj:
            self._adj[node_id] = {}
            if self.directed and self._reverse_adj is not None:
                self._reverse_adj[node_id] = {}
            self.num_nodes += 1
    
    def add_edge(self, src: int, dst: int, weight: float = 1.0):
        """Add an edge to the graph."""
        if dst not in self._adj[src]:
            self.num_edges += 1
        self._adj[src][dst] = weight
        
        if not self.directed:
            self._adj[dst][src] = weight
        elif self._reverse_adj is not None:
            self._reverse_adj[dst][src] = weight
    
    def remove_edge(self, src: int, dst: int):
        """Remove an edge from the graph."""
        if dst in self._adj[src]:
            del self._adj[src][dst]
            self.num_edges -= 1
            
            if not self.directed:
                if src in self._adj[dst]:
                    del self._adj[dst][src]
            elif self._reverse_adj is not None:
                if src in self._reverse_adj[dst]:
                    del self._reverse_adj[dst][src]
    
    def neighbors(self, node_id: int) -> List[int]:
        """Get neighbors of a node."""
        return list(self._adj[node_id].keys())
    
    def degree(self, node_id: int) -> int:
        """Get degree of a node."""
        return len(self._adj[node_id])
    
    def edge_index(self) -> Tensor:
        """Get edge index tensor."""
        src_list = []
        dst_list = []
        for src in self._adj:
            for dst in self._adj[src]:
                src_list.append(src)
                dst_list.append(dst)
        return torch.tensor([src_list, dst_list], dtype=torch.long)
    
    def to_sparse(self) -> sp.spmatrix:
        """Convert to scipy sparse matrix."""
        rows = []
        cols = []
        data = []
        
        for src in self._adj:
            for dst, weight in self._adj[src].items():
                rows.append(src)
                cols.append(dst)
                data.append(weight)
        
        return sp.csr_matrix(
            (data, (rows, cols)),
            shape=(self.num_nodes, self.num_nodes)
        )
    
    def __repr__(self) -> str:
        return f"AdjacencyList(nodes={self.num_nodes}, edges={self.num_edges})"
