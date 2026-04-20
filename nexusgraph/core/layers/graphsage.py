"""
GraphSAGE Layer
===============
Implements GraphSAGE (Sample and Aggregate) from:
"Inductive Representation Learning on Large Graphs" (Hamilton et al., 2017)
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Callable, List
from enum import Enum


class AggregatorType(Enum):
    """GraphSAGE aggregation strategies."""
    MEAN = "mean"
    MAX = "max"
    MIN = "min"
    SUM = "sum"
    LSTM = "lstm"
    ATTENTION = "attention"
    POOL = "pool"


class GraphSAGEConv(nn.Module):
    """
    GraphSAGE Convolutional Layer.
    
    Performs neighbor sampling and aggregation:
    h_v^(k) = σ(W_k · CONCAT(h_v^(k-1), AGG({h_u^(k-1) : u ∈ N(v)})))
    
    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension
        aggregator: Aggregation function type
        bias: Whether to include bias term
        activation: Activation function
        normalize: Whether to L2-normalize output features
        project: Whether to use learned projection before aggregation
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        aggregator: str = "mean",
        bias: bool = True,
        activation: Optional[Callable] = F.relu,
        normalize: bool = False,
        project: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.aggregator_type = aggregator.lower()
        self.activation = activation
        self.normalize = normalize
        self.dropout = dropout
        
        # Determine aggregation function
        if self.aggregator_type == "mean":
            self.aggregator = MeanAggregator()
        elif self.aggregator_type == "max":
            self.aggregator = MaxAggregator()
        elif self.aggregator_type == "min":
            self.aggregator = MinAggregator()
        elif self.aggregator_type == "sum":
            self.aggregator = SumAggregator()
        elif self.aggregator_type == "lstm":
            self.aggregator = LSTMAggregator(in_channels)
        elif self.aggregator_type == "attention":
            self.aggregator = AttentionAggregator(in_channels)
        elif self.aggregator_type == "pool":
            self.aggregator = PoolAggregator(in_channels)
        else:
            raise ValueError(f"Unknown aggregator: {aggregator}")
        
        # Self-neighbor concatenation dimension
        concat_dim = in_channels * 2 if project else in_channels
        
        # Output projection
        self.weight = nn.Parameter(Tensor(concat_dim, out_channels))
        
        # Optional projection before aggregation
        if project:
            self.self_weight = nn.Parameter(Tensor(in_channels, in_channels))
            nn.init.xavier_uniform_(self.self_weight)
        
        # Bias term
        if bias:
            self.bias = nn.Parameter(Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize parameters."""
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: Optional[int] = None,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features (num_nodes x in_channels)
            edge_index: Edge connectivity (2 x num_edges)
            num_nodes: Number of nodes
            edge_weight: Optional edge weights
            
        Returns:
            Updated node features (num_nodes x out_channels)
        """
        if num_nodes is None:
            num_nodes = x.shape[0]
        
        src, dst = edge_index
        
        # Self features
        h_self = x
        
        # Aggregate neighbor features
        h_neighbor = self.aggregator(x, edge_index, num_nodes, edge_weight)
        
        # Concatenate self and neighbor: [h_self || h_neighbor]
        h = torch.cat([h_self, h_neighbor], dim=-1)
        
        # Apply transformation
        h = torch.matmul(h, self.weight)
        
        # Apply bias and activation
        if self.bias is not None:
            h = h + self.bias
        
        if self.activation is not None:
            h = self.activation(h)
        
        # L2 normalize
        if self.normalize:
            h = F.normalize(h, p=2, dim=-1)
        
        # Apply dropout
        if self.training and self.dropout > 0:
            h = F.dropout(h, p=self.dropout, training=True)
        
        return h
    
    def __repr__(self) -> str:
        return f"GraphSAGEConv(in_channels={self.in_channels}, out_channels={self.out_channels}, aggregator={self.aggregator_type})"


class MeanAggregator(nn.Module):
    """Mean aggregation of neighbor features."""
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        src, dst = edge_index
        
        # Compute degree for normalization
        degree = torch.zeros(num_nodes, device=x.device)
        degree.scatter_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
        degree_inv = 1.0 / (degree + 1e-8)
        
        # Gather neighbor features
        h_neighbor = x[src]
        
        # Apply edge weights if provided
        if edge_weight is not None:
            h_neighbor = h_neighbor * edge_weight.unsqueeze(-1)
        
        # Aggregate by destination
        out = torch.zeros(num_nodes, x.shape[1], device=x.device)
        out = out.scatter_add_(0, dst.unsqueeze(-1).expand_as(h_neighbor), h_neighbor)
        
        # Normalize by degree
        out = out * degree_inv.unsqueeze(-1)
        
        return out


class MaxAggregator(nn.Module):
    """Max pooling aggregation of neighbor features."""
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        src, dst = edge_index
        
        # Create source-to-destination mapping
        out = torch.zeros(num_nodes, x.shape[1], device=x.device)
        
        # Group by destination and take max
        for i in range(edge_index.shape[1]):
            d = dst[i]
            s = src[i]
            out[d] = torch.maximum(out[d], x[s])
        
        return out


class MinAggregator(nn.Module):
    """Min pooling aggregation of neighbor features."""
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        src, dst = edge_index
        
        # Initialize with large values
        out = torch.full((num_nodes, x.shape[1]), float('inf'), device=x.device)
        
        # Group by destination and take min
        for i in range(edge_index.shape[1]):
            d = dst[i]
            s = src[i]
            out[d] = torch.minimum(out[d], x[s])
        
        # Replace inf with 0
        out = torch.where(torch.isinf(out), torch.zeros_like(out), out)
        
        return out


class SumAggregator(nn.Module):
    """Sum aggregation of neighbor features."""
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        src, dst = edge_index
        
        # Gather neighbor features
        h_neighbor = x[src]
        
        # Apply edge weights if provided
        if edge_weight is not None:
            h_neighbor = h_neighbor * edge_weight.unsqueeze(-1)
        
        # Aggregate by destination
        out = torch.zeros(num_nodes, x.shape[1], device=x.device)
        out = out.scatter_add_(0, dst.unsqueeze(-1).expand_as(h_neighbor), h_neighbor)
        
        return out


class LSTMAggregator(nn.Module):
    """
    LSTM-based aggregation (order-sensitive).
    Sorts neighbors by index before processing.
    """
    
    def __init__(self, in_channels: int):
        super().__init__()
        self.lstm = nn.LSTM(
            in_channels,
            in_channels,
            batch_first=True,
            bidirectional=True,
        )
        self.out_channels = in_channels * 2
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        src, dst = edge_index
        
        # Group neighbors by destination
        out = torch.zeros(num_nodes, self.out_channels, device=x.device)
        
        # Process each node
        for v in range(num_nodes):
            # Get neighbors of node v
            mask = dst == v
            neighbor_indices = src[mask]
            
            if len(neighbor_indices) == 0:
                continue
            
            # Get neighbor features and sort by index
            neighbor_features = x[neighbor_indices]
            sorted_indices = torch.argsort(neighbor_indices)
            neighbor_features = neighbor_features[sorted_indices]
            
            # Process through LSTM
            neighbor_features = neighbor_features.unsqueeze(0)  # Add batch dim
            _, (h_n, _) = self.lstm(neighbor_features)
            
            # Concatenate forward and backward hidden states
            h_combined = torch.cat([h_n[0], h_n[1]], dim=-1)
            out[v] = h_combined.squeeze(0)
        
        return out


class AttentionAggregator(nn.Module):
    """Attention-based weighted aggregation."""
    
    def __init__(self, in_channels: int):
        super().__init__()
        self.attention = nn.Linear(in_channels * 2, 1, bias=False)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        src, dst = edge_index
        
        # Self features for each neighbor
        h_self = x[dst]
        
        # Neighbor features
        h_neighbor = x[src]
        
        # Concatenate [h_self || h_neighbor]
        h_concat = torch.cat([h_self, h_neighbor], dim=-1)
        
        # Compute attention weights
        attention_scores = self.attention(h_concat)
        attention_weights = F.softmax(attention_scores, dim=0)
        
        # Apply edge weights if provided
        if edge_weight is not None:
            attention_weights = attention_weights * edge_weight.unsqueeze(-1)
        
        # Weighted sum
        h_agg = torch.zeros(num_nodes, x.shape[1], device=x.device)
        h_agg = h_agg.scatter_add_(0, dst.unsqueeze(-1).expand_as(h_neighbor), 
                                   h_neighbor * attention_weights)
        
        # Normalize by attention sum
        attention_sum = torch.zeros(num_nodes, 1, device=x.device)
        attention_sum = attention_sum.scatter_add_(0, dst.unsqueeze(-1), attention_weights)
        h_agg = h_agg / (attention_sum[dst] + 1e-8)
        
        return h_agg


class PoolAggregator(nn.Module):
    """Pooling-based aggregation using MLP."""
    
    def __init__(self, in_channels: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels),
            nn.ReLU(),
            nn.Linear(in_channels, in_channels),
        )
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        src, dst = edge_index
        
        # Project neighbor features
        h_proj = self.mlp(x[src])
        
        # Max pool neighbors
        out = torch.zeros(num_nodes, x.shape[1], device=x.device)
        
        for i in range(edge_index.shape[1]):
            d = dst[i]
            out[d] = torch.maximum(out[d], h_proj[i])
        
        return out


class BiSemanticAggregator(nn.Module):
    """
    Bidirectional semantic aggregation for heterogeneous graphs.
    Combines node-level and graph-level semantic information.
    """
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.node_attention = nn.Linear(in_channels, out_channels)
        self.graph_attention = nn.Linear(in_channels, out_channels)
        self.combine = nn.Linear(out_channels * 2, out_channels)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: int,
        batch: Optional[Tensor] = None,
    ) -> Tensor:
        # Node-level aggregation
        node_agg = MeanAggregator()(x, edge_index, num_nodes)
        
        # Graph-level (if batch provided)
        if batch is not None:
            graph_agg = self._graph_aggregate(x, batch)
            h_combined = torch.cat([node_agg, graph_agg], dim=-1)
        else:
            h_combined = torch.cat([node_agg, node_agg], dim=-1)
        
        return self.combine(h_combined)
    
    def _graph_aggregate(self, x: Tensor, batch: Tensor) -> Tensor:
        """Aggregate features within each graph in batch."""
        num_graphs = batch.max().item() + 1
        out = torch.zeros(num_graphs, x.shape[1], device=x.device)
        
        for g in range(num_graphs):
            mask = batch == g
            out[g] = x[mask].mean(dim=0)
        
        return out
