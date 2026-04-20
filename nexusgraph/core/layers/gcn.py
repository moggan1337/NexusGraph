"""
Graph Convolutional Network (GCN) Layer
========================================
Implements the Graph Convolutional Network layer from:
"Semi-Supervised Classification with Graph Convolutional Networks" (Kipf & Welling, 2017)
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Callable, Tuple
import numpy as np


class GCNConv(nn.Module):
    """
    Graph Convolutional Network Layer.
    
    Performs graph convolution on the normalized adjacency matrix:
    H' = σ(D^-1/2 A D^-1/2 H W + b)
    
    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension
        bias: Whether to include bias term
        activation: Activation function
        add_self_loops: Whether to add self-loops
        normalize: Whether to normalize adjacency matrix
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bias: bool = True,
        activation: Optional[Callable] = F.relu,
        add_self_loops: bool = True,
        normalize: bool = True,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.activation = activation
        self.add_self_loops = add_self_loops
        self.normalize = normalize
        
        # Learnable weight matrix
        self.weight = nn.Parameter(Tensor(in_channels, out_channels))
        
        # Bias term
        if bias:
            self.bias = nn.Parameter(Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize parameters with Xavier uniform."""
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor] = None,
        num_nodes: Optional[int] = None,
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features (num_nodes x in_channels)
            edge_index: Edge connectivity (2 x num_edges)
            edge_weight: Optional edge weights
            num_nodes: Number of nodes (for subgraphs)
            
        Returns:
            Updated node features (num_nodes x out_channels)
        """
        if num_nodes is None:
            num_nodes = x.shape[0]
        
        # Add self-loops
        if self.add_self_loops:
            edge_index = self._add_self_loops(edge_index, num_nodes)
        
        # Normalize adjacency matrix
        if self.normalize:
            edge_index, norm = self._normalize_edge_index(edge_index, num_nodes, edge_weight, x.dtype)
        else:
            norm = edge_weight
            if norm is not None:
                norm = norm.unsqueeze(-1) if norm.dim() == 1 else norm
        
        # Compute: H' = A @ H @ W
        h = torch.matmul(x, self.weight)
        
        # Propagate through edges
        h = self._propagate(edge_index, h, norm)
        
        # Apply bias and activation
        if self.bias is not None:
            h = h + self.bias
        
        if self.activation is not None:
            h = self.activation(h)
        
        return h
    
    def _add_self_loops(self, edge_index: Tensor, num_nodes: int) -> Tensor:
        """Add self-loops to edge index."""
        loop_index = torch.arange(num_nodes, device=edge_index.device)
        loop_index = loop_index.unsqueeze(0).repeat(2, 1)
        
        edge_index = torch.cat([edge_index, loop_index], dim=1)
        return edge_index
    
    def _normalize_edge_index(
        self,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Optional[Tensor],
        dtype: torch.dtype,
    ) -> Tuple[Tensor, Tensor]:
        """
        Normalize edge_index and compute normalization coefficients.
        
        Returns:
            Tuple of (normalized_edge_index, norm_coefficients)
        """
        src, dst = edge_index
        
        # Compute in-degree (number of incoming edges)
        # For undirected graph, degree = number of unique neighbors + self-loop
        degree = torch.zeros(num_nodes, dtype=dtype, device=edge_index.device)
        degree.scatter_add_(0, src, torch.ones_like(src, dtype=dtype))
        degree.scatter_add_(0, dst, torch.ones_like(dst, dtype=dtype))
        
        # Symmetric normalization: D^-1/2
        degree_inv_sqrt = degree.pow(-0.5)
        degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0
        
        # Normalization coefficient for each edge: sqrt(d_i) * sqrt(d_j)
        norm = degree_inv_sqrt[src] * degree_inv_sqrt[dst]
        
        if edge_weight is not None:
            norm = norm * edge_weight
        
        return edge_index, norm
    
    def _propagate(self, edge_index: Tensor, h: Tensor, norm: Optional[Tensor]) -> Tensor:
        """Propagate node features through edges."""
        src, dst = edge_index
        
        # Gather source node features
        h_j = h[src]
        
        # Apply normalization
        if norm is not None:
            h_j = h_j * norm.unsqueeze(-1)
        
        # Aggregate at destination nodes
        out = torch.zeros_like(h)
        out = out.scatter_add_(0, dst.unsqueeze(-1).expand_as(h_j), h_j)
        
        return out
    
    def message(self, x_j: Tensor, norm: Optional[Tensor] = None) -> Tensor:
        """Message function for message passing interface."""
        if norm is not None:
            return x_j * norm.unsqueeze(-1)
        return x_j
    
    def update(self, aggr_out: Tensor) -> Tensor:
        """Update function for message passing interface."""
        if self.activation is not None:
            aggr_out = self.activation(aggr_out)
        return aggr_out
    
    def __repr__(self) -> str:
        return f"GCNConv(in_channels={self.in_channels}, out_channels={self.out_channels})"


class ChebConv(nn.Module):
    """
    Chebyshev Spectral Graph Convolution Layer.
    
    Implements Chebyshev polynomial approximation from:
    "Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering"
    
    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension
        K: Chebyshev polynomial order
        bias: Whether to include bias term
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        K: int = 3,
        bias: bool = True,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.K = K
        
        # Chebyshev coefficients
        self.weight = nn.Parameter(Tensor(in_channels * K, out_channels))
        
        if bias:
            self.bias = nn.Parameter(Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor] = None,
        num_nodes: Optional[int] = None,
    ) -> Tensor:
        """Forward pass using Chebyshev polynomials."""
        if num_nodes is None:
            num_nodes = x.shape[0]
        
        # Compute Laplacian
        edge_index, _ = self._add_self_loops(edge_index, num_nodes)
        L = self._compute_laplacian(edge_index, num_nodes, edge_weight, x.dtype)
        
        # Compute scaled Laplacian
        lambda_max = 2.0  # Approximation for normalized Laplacian
        L_scaled = (2.0 / lambda_max) * L - torch.eye(num_nodes, device=x.device)
        
        # Chebyshev polynomials
        x_list = [x]
        x_prev = x
        
        for _ in range(1, self.K):
            x_new = 2 * torch.matmul(L_scaled, x_prev) - x_list[-1]
            x_list.append(x_new)
            x_prev = x_new
        
        # Concatenate and apply weights
        x_cat = torch.cat(x_list, dim=-1)
        h = torch.matmul(x_cat, self.weight)
        
        if self.bias is not None:
            h = h + self.bias
        
        return h
    
    def _add_self_loops(self, edge_index: Tensor, num_nodes: int) -> Tuple[Tensor, Optional[Tensor]]:
        """Add self-loops."""
        loop_index = torch.arange(num_nodes, device=edge_index.device).unsqueeze(0).repeat(2, 1)
        edge_index = torch.cat([edge_index, loop_index], dim=1)
        return edge_index, None
    
    def _compute_laplacian(
        self,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Optional[Tensor],
        dtype: torch.dtype,
    ) -> Tensor:
        """Compute graph Laplacian matrix."""
        src, dst = edge_index
        
        degree = torch.zeros(num_nodes, dtype=dtype, device=edge_index.device)
        degree.scatter_add_(0, src, torch.ones_like(src, dtype=dtype))
        
        L = torch.zeros(num_nodes, num_nodes, dtype=dtype, device=edge_index.device)
        
        edge_weight_tuple = tuple(edge_weight.cpu().numpy()) if edge_weight is not None else None
        
        for i, (s, d) in enumerate(zip(src.tolist(), dst.tolist())):
            w = edge_weight_tuple[i] if edge_weight_tuple else 1.0
            L[s, s] += w
            L[d, d] += w
            L[s, d] -= w
            L[d, s] -= w
        
        return L
