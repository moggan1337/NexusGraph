"""
Graph Attention Network (GAT) Layer
====================================
Implements Graph Attention Networks from:
"Graph Attention Networks" (Veličković et al., 2018)
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Callable, Tuple, List
import math


class GATConv(nn.Module):
    """
    Graph Attention Network Layer.
    
    Computes attention coefficients between neighboring nodes:
    α_ij = softmax(LeakyReLU(a^T [W h_i || W h_j]))
    
    And updates node features:
    h_i' = σ(Σ_j α_ij W h_j)
    
    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension
        heads: Number of attention heads
        concat_heads: Whether to concatenate heads (True) or average (False)
        dropout: Dropout probability
        negative_slope: LeakyReLU negative slope
        bias: Whether to include bias term
        activation: Activation function
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        concat_heads: bool = True,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
        bias: bool = True,
        activation: Optional[Callable] = F.elu,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat_heads = concat_heads
        self.negative_slope = negative_slope
        self.activation = activation
        
        # Effective output dimension
        if concat_heads:
            self.out_dim = out_channels * heads
        else:
            self.out_dim = out_channels
        
        # Attention mechanism
        self.weight = nn.Parameter(Tensor(in_channels, self.out_dim))
        self.att = nn.Parameter(Tensor(2 * self.out_dim, heads))
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Bias
        if bias and not concat_heads:
            self.bias = nn.Parameter(Tensor(self.out_dim))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize parameters using Xavier."""
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.att)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: Optional[int] = None,
        edge_weight: Optional[Tensor] = None,
        return_attention: bool = False,
    ) -> Tensor | Tuple[Tensor, Tensor]:
        """
        Forward pass.
        
        Args:
            x: Node features (num_nodes x in_channels)
            edge_index: Edge connectivity (2 x num_edges)
            num_nodes: Number of nodes
            edge_weight: Optional edge weights
            return_attention: Whether to return attention coefficients
            
        Returns:
            Updated node features, optionally with attention weights
        """
        if num_nodes is None:
            num_nodes = x.shape[0]
        
        # Linear transformation
        h = torch.matmul(x, self.weight)
        h = self.dropout(h)
        
        # Split into heads
        h = h.view(-1, self.heads, self.out_channels)
        
        # Compute attention
        src, dst = edge_index
        
        # Get source and destination features for each head
        h_src = h[src]  # (num_edges, heads, out_channels)
        h_dst = h[dst]  # (num_edges, heads, out_channels)
        
        # Concatenate for attention computation
        h_concat = torch.cat([h_src, h_dst], dim=-1)  # (num_edges, heads, 2*out_channels)
        
        # Compute attention scores: LeakyReLU(a^T [h_i || h_j])
        att_scores = torch.einsum('ehd,dh->eh', h_concat, self.att)  # (num_edges, heads)
        att_scores = F.leaky_relu(att_scores, negative_slope=self.negative_slope)
        
        # Apply edge weights if provided
        if edge_weight is not None:
            att_scores = att_scores * edge_weight.unsqueeze(-1)
        
        # Softmax over incoming edges for each node
        att_weights = self._softmax(att_scores, dst, num_nodes)  # (num_edges, heads)
        att_weights = self.dropout(att_weights)
        
        # Aggregate neighbor features
        h_agg = self._aggregate(h_src, att_weights, dst, num_nodes)
        
        # Concatenate or average heads
        if self.concat_heads:
            h_agg = h_agg.view(-1, self.heads * self.out_channels)
        else:
            h_agg = h_agg.mean(dim=1)  # Average over heads
        
        # Apply bias and activation
        if self.bias is not None:
            h_agg = h_agg + self.bias
        
        if self.activation is not None:
            h_agg = self.activation(h_agg)
        
        if return_attention:
            return h_agg, att_weights
        return h_agg
    
    def _softmax(
        self,
        scores: Tensor,
        dst: Tensor,
        num_nodes: int,
    ) -> Tensor:
        """
        Compute softmax over incoming edges for each node.
        
        Args:
            scores: Attention scores (num_edges, heads)
            dst: Destination node indices (num_edges,)
            num_nodes: Number of nodes
            
        Returns:
            Normalized attention weights (num_edges, heads)
        """
        # Compute max score for each destination (for numerical stability)
        max_scores = scores.max(dim=0, keepdim=True)[0]
        scores_stable = scores - max_scores
        
        # Exponential
        exp_scores = torch.exp(scores_stable)
        
        # Sum exponentials by destination
        denom = torch.zeros(num_nodes, scores.shape[1], device=scores.device)
        denom = denom.scatter_add(0, dst.unsqueeze(-1).expand_as(exp_scores), exp_scores)
        
        # Normalize
        att_weights = exp_scores / (denom[dst] + 1e-16)
        
        return att_weights
    
    def _aggregate(
        self,
        h_src: Tensor,
        att_weights: Tensor,
        dst: Tensor,
        num_nodes: int,
    ) -> Tensor:
        """
        Aggregate neighbor features weighted by attention.
        
        Args:
            h_src: Source node features (num_edges, heads, out_channels)
            att_weights: Attention weights (num_edges, heads)
            dst: Destination indices (num_edges,)
            num_nodes: Number of nodes
            
        Returns:
            Aggregated features (num_nodes, heads, out_channels)
        """
        # Weighted features: h_j * α_ij
        h_weighted = h_src * att_weights.unsqueeze(-1)
        
        # Aggregate by destination
        out = torch.zeros(num_nodes, self.heads, self.out_channels, device=h_src.device)
        out = out.scatter_add_(0, dst.unsqueeze(-1).unsqueeze(-1).expand_as(h_weighted), h_weighted)
        
        return out
    
    def __repr__(self) -> str:
        return f"GATConv(in_channels={self.in_channels}, out_channels={self.out_channels}, heads={self.heads})"


class GATv2Conv(nn.Module):
    """
    GATv2: Faster Attention Mechanization.
    
    Implements the improved attention from:
    "How Attentive are Graph Attention Networks?" (Shlomi et al., 2022)
    
    Uses a shared attention mechanism regardless of order.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        concat_heads: bool = True,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
        bias: bool = True,
        activation: Optional[Callable] = F.elu,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat_heads = concat_heads
        
        if concat_heads:
            self.out_dim = out_channels * heads
        else:
            self.out_dim = out_channels
        
        # Shared attention MLP (2-layer with activation between)
        self.lin = nn.Linear(in_channels, self.out_dim)
        self.att = nn.Sequential(
            nn.Linear(self.out_dim, 1, bias=False),
            nn.LeakyReLU(negative_slope),
        )
        
        self.dropout = nn.Dropout(dropout)
        
        if bias and not concat_heads:
            self.bias = nn.Parameter(Tensor(self.out_dim))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att[0].weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: Optional[int] = None,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        if num_nodes is None:
            num_nodes = x.shape[0]
        
        h = self.lin(x)
        h = h.view(-1, self.heads, self.out_channels)
        h = self.dropout(h)
        
        src, dst = edge_index
        
        # Get features
        h_src = h[src]
        h_dst = h[dst]
        
        # Compute attention - sum both directions first
        h_sum = h_src + h_dst  # Order-invariant
        att_scores = self.att(h_sum).squeeze(-1)  # (num_edges, heads)
        
        # Apply edge weights
        if edge_weight is not None:
            att_scores = att_scores * edge_weight.unsqueeze(-1)
        
        # Softmax
        att_weights = self._softmax(att_scores, dst, num_nodes)
        att_weights = self.dropout(att_weights)
        
        # Aggregate
        h_weighted = h_src * att_weights.unsqueeze(-1)
        out = torch.zeros(num_nodes, self.heads, self.out_channels, device=x.device)
        out = out.scatter_add_(0, dst.unsqueeze(-1).unsqueeze(-1).expand_as(h_weighted), h_weighted)
        
        if self.concat_heads:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)
        
        if self.bias is not None:
            out = out + self.bias
        
        return out
    
    def _softmax(self, scores, dst, num_nodes):
        max_scores = scores.max(dim=0, keepdim=True)[0]
        scores_stable = scores - max_scores
        exp_scores = torch.exp(scores_stable)
        denom = torch.zeros(num_nodes, scores.shape[1], device=scores.device)
        denom = denom.scatter_add(0, dst.unsqueeze(-1).expand_as(exp_scores), exp_scores)
        return exp_scores / (denom[dst] + 1e-16)


class SignedAttentionConv(nn.Module):
    """
    Signed Graph Attention for graphs with positive/negative edges.
    Separates attention for positive and negative edges.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        
        self.heads = heads
        self.out_dim = out_channels * heads
        
        self.pos_lin = nn.Linear(in_channels, self.out_dim)
        self.neg_lin = nn.Linear(in_channels, self.out_dim)
        self.att_pos = nn.Parameter(Tensor(1, heads, 2 * out_channels))
        self.att_neg = nn.Parameter(Tensor(1, heads, 2 * out_channels))
        
        self.dropout = nn.Dropout(dropout)
        
        if bias:
            self.bias = nn.Parameter(Tensor(self.out_dim))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.pos_lin.weight)
        nn.init.xavier_uniform_(self.neg_lin.weight)
        nn.init.xavier_uniform_(self.att_pos)
        nn.init.xavier_uniform_(self.att_neg)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(
        self,
        x: Tensor,
        pos_edge_index: Tensor,
        neg_edge_index: Tensor,
        num_nodes: Optional[int] = None,
    ) -> Tensor:
        if num_nodes is None:
            num_nodes = x.shape[0]
        
        # Transform features
        h = self.pos_lin(x) + self.neg_lin(x)
        h = h.view(-1, self.heads, self.out_channels // self.heads)
        
        # Positive edges
        pos_out = self._compute_attention(x, pos_edge_index, h, self.att_pos, num_nodes)
        
        # Negative edges
        neg_out = self._compute_attention(x, neg_edge_index, h, self.att_neg, num_nodes)
        
        # Combine positive and negative contributions
        out = pos_out - neg_out
        out = out.view(-1, self.heads * (self.out_channels // self.heads))
        
        if self.bias is not None:
            out = out + self.bias
        
        return F.elu(out)
    
    def _compute_attention(self, x, edge_index, h, att, num_nodes):
        if edge_index.shape[1] == 0:
            return torch.zeros(num_nodes, self.heads, self.out_dim // self.heads, device=x.device)
        
        src, dst = edge_index
        h_src = h[src]
        h_dst = h[dst]
        
        h_concat = torch.cat([h_src, h_dst], dim=-1)
        att_scores = torch.einsum('ehd,bhd->eh', h_concat, att)
        att_scores = F.leaky_relu(att_scores, negative_slope=0.2)
        
        att_weights = self._softmax(att_scores, dst, num_nodes)
        
        h_weighted = h_src * att_weights.unsqueeze(-1)
        out = torch.zeros(num_nodes, self.heads, self.out_dim // self.heads, device=x.device)
        out = out.scatter_add_(0, dst.unsqueeze(-1).unsqueeze(-1).expand_as(h_weighted), h_weighted)
        
        return out
    
    def _softmax(self, scores, dst, num_nodes):
        max_scores = scores.max(dim=0, keepdim=True)[0]
        exp_scores = torch.exp(scores - max_scores)
        denom = torch.zeros(num_nodes, scores.shape[1], device=scores.device)
        denom = denom.scatter_add(0, dst.unsqueeze(-1).expand_as(exp_scores), exp_scores)
        return exp_scores / (denom[dst] + 1e-16)
