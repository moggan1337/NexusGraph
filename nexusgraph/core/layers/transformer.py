"""
Transformer-based Graph Convolution Layer
=========================================
Implements transformer-style attention for graph representation learning.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple
import math


class TransformerConv(nn.Module):
    """
    Transformer-style Graph Convolution Layer.
    
    Combines multi-head self-attention with position-wise feed-forward networks
    for graph-structured data.
    
    Based on: "Attention Is All You Need" adapted for graphs.
    
    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension
        heads: Number of attention heads
        concat: Whether to concatenate heads
        dropout: Dropout probability
        bias: Whether to include bias
        edge_dim: Edge feature dimension
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 8,
        concat: bool = True,
        dropout: float = 0.0,
        bias: bool = True,
        edge_dim: Optional[int] = None,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        
        if concat:
            self.out_dim = out_channels
            self.head_dim = out_channels // heads
        else:
            self.out_dim = out_channels
            self.head_dim = out_channels
        
        assert out_channels % heads == 0, "out_channels must be divisible by heads"
        
        # Linear projections
        self.q_proj = nn.Linear(in_channels, self.out_dim)
        self.k_proj = nn.Linear(in_channels, self.out_dim)
        self.v_proj = nn.Linear(in_channels, self.out_dim)
        self.edge_proj = nn.Linear(edge_dim, self.out_dim) if edge_dim else None
        
        # Output projection
        self.out_proj = nn.Linear(self.out_dim, self.out_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(self.out_dim, self.out_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.out_dim * 4, self.out_dim),
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(self.out_dim)
        self.norm2 = nn.LayerNorm(self.out_dim)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        if bias:
            self.bias = nn.Parameter(Tensor(self.out_dim))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize parameters."""
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.xavier_uniform_(self.ffn[0].weight)
        nn.init.xavier_uniform_(self.ffn[2].weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        num_nodes: Optional[int] = None,
    ) -> Tensor:
        """
        Forward pass with multi-head attention.
        
        Args:
            x: Node features (N x in_channels)
            edge_index: Edge connectivity (2 x E)
            edge_attr: Edge features (E x edge_dim)
            num_nodes: Number of nodes
            
        Returns:
            Updated features (N x out_channels)
        """
        if num_nodes is None:
            num_nodes = x.shape[0]
        
        # Compute Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for multi-head attention
        q = q.view(-1, self.heads, self.head_dim)
        k = k.view(-1, self.heads, self.head_dim)
        v = v.view(-1, self.heads, self.head_dim)
        
        # Multi-head attention with edge features
        h_att = self._multi_head_attention(q, k, v, edge_index, edge_attr, num_nodes)
        
        # First residual + norm
        h = self.norm1(x + self.dropout1(h_att))
        
        # Feed-forward with second residual + norm
        h = self.norm2(h + self.dropout2(self.ffn(h)))
        
        if self.bias is not None:
            h = h + self.bias
        
        return h
    
    def _multi_head_attention(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor],
        num_nodes: int,
    ) -> Tensor:
        """Compute multi-head attention with edge features."""
        src, dst = edge_index
        
        # Get Q, K, V for edges
        q_src = q[src]  # (E, heads, head_dim)
        k_dst = k[dst]
        v_dst = v[dst]
        
        # Add edge bias to keys if edge features provided
        if edge_attr is not None and self.edge_proj is not None:
            edge_bias = self.edge_proj(edge_attr)
            edge_bias = edge_bias.view(-1, self.heads, self.head_dim)
            k_dst = k_dst + edge_bias
        
        # Scaled dot-product attention
        scale = math.sqrt(self.head_dim)
        att_scores = torch.einsum('ehd,ehd->eh', q_src, k_dst) / scale
        att_weights = F.softmax(att_scores, dim=1)
        
        # Apply attention
        messages = att_weights.unsqueeze(-1) * v_dst
        
        # Aggregate to destinations
        out = torch.zeros(num_nodes, self.heads, self.head_dim, device=q.device)
        out = out.scatter_add_(0, dst.unsqueeze(-1).unsqueeze(-1).expand_as(messages), messages)
        
        return out.view(-1, self.heads * self.head_dim)
    
    def __repr__(self):
        return f"TransformerConv(in={self.in_channels}, out={self.out_channels}, heads={self.heads})"


class DirectionalTransformerConv(nn.Module):
    """
    Directional Transformer that distinguishes in-edges and out-edges.
    Useful for directed graphs and knowledge graphs.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        dropout: float = 0.0,
        edge_dim: Optional[int] = None,
    ):
        super().__init__()
        
        self.heads = heads
        self.head_dim = out_channels // heads
        
        # Separate attention for each relation type
        self.q_proj = nn.Linear(in_channels, out_channels)
        self.k_proj_in = nn.Linear(in_channels, out_channels)
        self.k_proj_out = nn.Linear(in_channels, out_channels)
        self.v_proj = nn.Linear(in_channels, out_channels)
        
        if edge_dim:
            self.edge_proj = nn.Linear(edge_dim, out_channels)
        
        self.out_proj = nn.Linear(out_channels, out_channels)
        
        self.norm1 = nn.LayerNorm(out_channels)
        self.norm2 = nn.LayerNorm(out_channels)
        
        self.ffn = nn.Sequential(
            nn.Linear(out_channels, out_channels * 4),
            nn.ReLU(),
            nn.Linear(out_channels * 4, out_channels),
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        num_nodes: Optional[int] = None,
    ) -> Tensor:
        if num_nodes is None:
            num_nodes = x.shape[0]
        
        q = self.q_proj(x)
        k_in = self.k_proj_in(x)
        k_out = self.k_proj_out(x)
        v = self.v_proj(x)
        
        q = q.view(-1, self.heads, self.head_dim)
        k_in = k_in.view(-1, self.heads, self.head_dim)
        k_out = k_out.view(-1, self.heads, self.head_dim)
        v = v.view(-1, self.heads, self.head_dim)
        
        # Process incoming edges
        src, dst = edge_index
        h_in = self._compute_attention(q[dst], k_in[src], v[src], edge_attr, dst, num_nodes)
        
        # Process outgoing edges  
        h_out = self._compute_attention(q[src], k_out[dst], v[dst], edge_attr, src, num_nodes)
        
        # Combine in and out directions
        h = h_in + h_out
        
        h = self.norm1(x + self.dropout(h))
        h = self.norm2(h + self.dropout(self.ffn(h)))
        
        return h
    
    def _compute_attention(self, q, k, v, edge_attr, dst_idx, num_nodes):
        scale = math.sqrt(self.head_dim)
        att_scores = torch.einsum('ehd,ehd->eh', q, k) / scale
        
        if edge_attr is not None and hasattr(self, 'edge_proj'):
            edge_bias = self.edge_proj(edge_attr).view(-1, self.heads, self.head_dim)
            att_scores = att_scores + torch.einsum('ehd,ehd->eh', q, edge_bias) / scale
        
        att_weights = F.softmax(att_scores, dim=1)
        messages = att_weights.unsqueeze(-1) * v
        
        out = torch.zeros(num_nodes, self.heads, self.head_dim, device=q.device)
        out = out.scatter_add_(0, dst_idx.unsqueeze(-1).unsqueeze(-1).expand_as(messages), messages)
        
        return out.view(-1, self.heads * self.head_dim)


class GeneralTransformerConv(nn.Module):
    """
    General Transformer supporting arbitrary message types.
    Can handle heterogeneous graphs with different node/edge types.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_edge_types: int = 1,
        heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.num_edge_types = num_edge_types
        self.heads = heads
        self.head_dim = out_channels // heads
        
        # Edge-type specific transformations
        self.edge_type_proj = nn.ModuleList([
            nn.Linear(in_channels * 2, out_channels) for _ in range(num_edge_types)
        ])
        
        # Shared attention
        self.q_proj = nn.Linear(out_channels, out_channels)
        self.k_proj = nn.Linear(out_channels, out_channels)
        self.v_proj = nn.Linear(out_channels, out_channels)
        self.out_proj = nn.Linear(out_channels, out_channels)
        
        self.norm1 = nn.LayerNorm(out_channels)
        self.norm2 = nn.LayerNorm(out_channels)
        
        self.ffn = nn.Sequential(
            nn.Linear(out_channels, out_channels * 4),
            nn.ReLU(),
            nn.Linear(out_channels * 4, out_channels),
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_type: Optional[Tensor] = None,
        num_nodes: Optional[int] = None,
    ) -> Tensor:
        if num_nodes is None:
            num_nodes = x.shape[0]
        
        src, dst = edge_index
        
        # Project based on edge type
        if edge_type is None:
            edge_type = torch.zeros(edge_index.shape[1], dtype=torch.long, device=edge_index.device)
        
        h_msg = torch.zeros(edge_index.shape[1], self.heads * self.head_dim, device=x.device)
        
        for etype in range(self.num_edge_types):
            mask = edge_type == etype
            if mask.sum() == 0:
                continue
            
            edges = edge_index[:, mask]
            s, d = edges
            
            msg_input = torch.cat([x[s], x[d]], dim=-1)
            h_msg[mask] = self.edge_type_proj[etype](msg_input)
        
        # Multi-head attention
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        q = q.view(-1, self.heads, self.head_dim)
        k = k.view(-1, self.heads, self.head_dim)
        v = v.view(-1, self.heads, self.head_dim)
        
        # Attention from message features
        h_msg = h_msg.view(-1, self.heads, self.head_dim)
        
        scale = math.sqrt(self.head_dim)
        att_scores = torch.einsum('ehd,ehd->eh', q[dst], h_msg) / scale
        att_weights = F.softmax(att_scores, dim=1)
        
        messages = att_weights.unsqueeze(-1) * v[dst]
        
        out = torch.zeros(num_nodes, self.heads, self.head_dim, device=x.device)
        out = out.scatter_add_(0, dst.unsqueeze(-1).unsqueeze(-1).expand_as(messages), messages)
        
        out = out.view(-1, self.heads * self.head_dim)
        out = self.out_proj(out)
        
        out = self.norm1(x + self.dropout(out))
        out = self.norm2(out + self.dropout(self.ffn(out)))
        
        return out
