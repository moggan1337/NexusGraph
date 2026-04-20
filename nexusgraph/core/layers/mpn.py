"""
Message Passing Neural Network (MPNN) Layer
============================================
Implements a flexible Message Passing Neural Network framework based on:
"Neural Message Passing for Quantum Chemistry" (Gilmer et al., 2017)

Supports various message and update functions.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Callable, List, Dict, Tuple, Union
from abc import ABC, abstractmethod
from enum import Enum


class MessageType(Enum):
    """Message function types."""
    LINEAR = "linear"
    MLP = "mlp"
    INTERACTION_NET = "interaction_net"
    DOT_PRODUCT = "dot_product"
    CONSTANT = "constant"


class UpdateType(Enum):
    """Update function types."""
    GRU = "gru"
    LSTM = "lstm"
    MLP = "mlp"
    RESIDUAL = "residual"
    IDENTITY = "identity"


class MessagePassingLayer(nn.Module):
    """
    Flexible Message Passing Neural Network Layer.
    
    The message passing framework consists of:
    1. Message function: m_ij = f_m(h_i, h_j, e_ij)
    2. Aggregation function: m_i = AGG_j∈N(i) (m_ij)
    3. Update function: h_i' = f_u(h_i, m_i)
    
    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension
        message_type: Type of message function
        update_type: Type of update function
        num_layers: Number of layers in MLP
        aggregation: Neighbor aggregation method ('mean', 'max', 'sum', 'attention')
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        message_type: str = "mlp",
        update_type: str = "gru",
        num_layers: int = 2,
        aggregation: str = "sum",
        dropout: float = 0.0,
        edge_features_dim: Optional[int] = None,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.message_type = message_type
        self.update_type = update_type
        self.aggregation = aggregation
        self.edge_features_dim = edge_features_dim
        
        # Message function
        self.message_net = self._build_message_net(num_layers)
        
        # Update function
        self.update_net = self._build_update_net()
        
        # Output projection
        self.out_proj = nn.Linear(out_channels, out_channels)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def _build_message_net(self, num_layers: int) -> nn.Module:
        """Build the message function network."""
        msg_in_dim = self.in_channels * 2
        if self.edge_features_dim is not None:
            msg_in_dim += self.edge_features_dim
        
        if self.message_type == "linear":
            return nn.Linear(msg_in_dim, self.out_channels)
        
        elif self.message_type == "mlp":
            layers = []
            dim = msg_in_dim
            for _ in range(num_layers - 1):
                layers.append(nn.Linear(dim, dim))
                layers.append(nn.ReLU())
            layers.append(nn.Linear(dim, self.out_channels))
            return nn.Sequential(*layers)
        
        elif self.message_type == "dot_product":
            return DotProductMessage(self.in_channels, self.out_channels)
        
        elif self.message_type == "interaction_net":
            return InteractionNetMessage(msg_in_dim, self.out_channels)
        
        else:
            raise ValueError(f"Unknown message type: {self.message_type}")
    
    def _build_update_net(self) -> nn.Module:
        """Build the update function network."""
        if self.update_type == "gru":
            return nn.GRU(self.out_channels, self.out_channels, batch_first=True)
        
        elif self.update_type == "lstm":
            return nn.LSTM(self.out_channels, self.out_channels, batch_first=True)
        
        elif self.update_type == "mlp":
            return nn.Sequential(
                nn.Linear(self.in_channels + self.out_channels, self.out_channels),
                nn.ReLU(),
                nn.Linear(self.out_channels, self.out_channels),
            )
        
        elif self.update_type == "residual":
            return ResidualUpdate(self.in_channels, self.out_channels)
        
        else:
            return nn.Identity()
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_features: Optional[Tensor] = None,
        num_nodes: Optional[int] = None,
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features (num_nodes x in_channels)
            edge_index: Edge connectivity (2 x num_edges)
            edge_features: Optional edge features (num_edges x edge_dim)
            num_nodes: Number of nodes
            
        Returns:
            Updated node features (num_nodes x out_channels)
        """
        if num_nodes is None:
            num_nodes = x.shape[0]
        
        src, dst = edge_index
        
        # Compute messages
        messages = self._compute_messages(x, src, dst, edge_features)
        
        # Aggregate messages
        aggregated = self._aggregate_messages(messages, dst, num_nodes)
        
        # Update node features
        h_new = self._update(x, aggregated)
        
        return h_new
    
    def _compute_messages(
        self,
        x: Tensor,
        src: Tensor,
        dst: Tensor,
        edge_features: Optional[Tensor],
    ) -> Tensor:
        """Compute messages from source to destination nodes."""
        # Get features
        h_src = x[src]
        h_dst = x[dst]
        
        # Concatenate source and destination features
        msg_input = torch.cat([h_src, h_dst], dim=-1)
        
        # Add edge features if provided
        if edge_features is not None and self.edge_features_dim is not None:
            msg_input = torch.cat([msg_input, edge_features], dim=-1)
        
        # Compute messages
        messages = self.message_net(msg_input)
        messages = F.relu(messages)
        
        return self.dropout(messages)
    
    def _aggregate_messages(
        self,
        messages: Tensor,
        dst: Tensor,
        num_nodes: int,
    ) -> Tensor:
        """Aggregate messages from neighbors."""
        if self.aggregation == "sum":
            out = torch.zeros(num_nodes, self.out_channels, device=messages.device)
            out = out.scatter_add_(0, dst.unsqueeze(-1).expand_as(messages), messages)
        
        elif self.aggregation == "mean":
            out = torch.zeros(num_nodes, self.out_channels, device=messages.device)
            count = torch.zeros(num_nodes, device=messages.device)
            out = out.scatter_add_(0, dst.unsqueeze(-1).expand_as(messages), messages)
            count = count.scatter_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
            out = out / (count.unsqueeze(-1) + 1e-8)
        
        elif self.aggregation == "max":
            out = torch.full((num_nodes, self.out_channels), float('-inf'), device=messages.device)
            for i, d in enumerate(dst):
                out[d] = torch.maximum(out[d], messages[i])
            out = torch.where(torch.isinf(out), torch.zeros_like(out), out)
        
        elif self.aggregation == "attention":
            # Simple attention-based aggregation
            att_scores = torch.sum(messages ** 2, dim=-1, keepdim=True)
            att_weights = F.softmax(att_scores, dim=0)
            out = torch.zeros(num_nodes, self.out_channels, device=messages.device)
            out = out.scatter_add_(0, dst.unsqueeze(-1).expand_as(messages), messages * att_weights)
        
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")
        
        return out
    
    def _update(self, x: Tensor, aggregated: Tensor) -> Tensor:
        """Update node features using aggregated messages."""
        if self.update_type == "gru":
            combined = torch.stack([x, aggregated], dim=1)
            _, h_new = self.update_net(combined)
            return h_new.squeeze(0)
        
        elif self.update_type == "lstm":
            combined = torch.stack([x, aggregated], dim=1)
            _, (h_new, _) = self.update_net(combined)
            return h_new.squeeze(0)
        
        elif self.update_type == "mlp":
            combined = torch.cat([x, aggregated], dim=-1)
            return self.update_net(combined)
        
        elif self.update_type == "residual":
            return self.update_net(x, aggregated)
        
        else:
            return aggregated
    
    def __repr__(self) -> str:
        return f"MessagePassingLayer(in={self.in_channels}, out={self.out_channels})"


class MPNLayer(MessagePassingLayer):
    """
    Alias for MessagePassingLayer for backward compatibility.
    """
    pass


class DotProductMessage(nn.Module):
    """Dot product based message function."""
    
    def __init__(self, channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Linear(channels, out_channels)
        self.out_channels = out_channels
    
    def forward(self, x: Tensor) -> Tensor:
        """Compute dot product messages."""
        h_src, h_dst = x.chunk(2, dim=-1)
        return self.proj(h_src * h_dst)


class InteractionNetMessage(nn.Module):
    """Interaction Network style message function."""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.lin1 = nn.Linear(in_channels, out_channels)
        self.lin2 = nn.Linear(out_channels, out_channels)
    
    def forward(self, x: Tensor) -> Tensor:
        return self.lin2(F.relu(self.lin1(x)))


class ResidualUpdate(nn.Module):
    """Residual connection based update."""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.lin = nn.Linear(in_channels + out_channels, out_channels)
        self.norm = nn.LayerNorm(out_channels)
    
    def forward(self, x: Tensor, msg: Tensor) -> Tensor:
        combined = torch.cat([x, msg], dim=-1)
        out = self.lin(combined)
        return self.norm(x + out)


class SetTransformerLayer(nn.Module):
    """
    Set Transformer inspired message passing layer.
    Uses multi-head attention for message computation.
    """
    
    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        dim_ffn: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        
        # Multi-head attention
        self.q_proj = nn.Linear(channels, channels)
        self.k_proj = nn.Linear(channels, channels)
        self.v_proj = nn.Linear(channels, channels)
        self.out_proj = nn.Linear(channels, channels)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(channels, dim_ffn),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ffn, channels),
        )
        
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: int,
    ) -> Tensor:
        src, dst = edge_index
        
        # Prepare queries, keys, values
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for multi-head attention
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_heads, self.head_dim)
        v = v.view(-1, self.num_heads, self.head_dim)
        
        # Compute attention for edges
        q_src = q[src]  # (num_edges, num_heads, head_dim)
        k_dst = k[dst]
        v_dst = v[dst]
        
        # Scaled dot-product attention
        att_scores = torch.einsum('ehd,ehd->eh', q_src, k_dst) / (self.head_dim ** 0.5)
        att_weights = F.softmax(att_scores, dim=1)
        
        # Apply attention to values
        messages = att_weights.unsqueeze(-1) * v_dst
        
        # Aggregate messages
        out = torch.zeros(num_nodes, self.num_heads, self.head_dim, device=x.device)
        out = out.scatter_add_(0, dst.unsqueeze(-1).unsqueeze(-1).expand_as(messages), messages)
        
        # Reshape and project
        out = out.view(-1, self.channels)
        out = self.out_proj(out)
        
        # Add & Norm with skip connection
        out = self.norm1(x + self.dropout(out))
        
        # Feed-forward
        out = self.norm2(out + self.ffn(out))
        
        return out


class PPMPConv(MessagePassingLayer):
    """
    Pointer-to-Pointer Message Passing (PPMP) layer.
    Used for learning edge representations.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_channels: int,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            message_type="mlp",
            update_type="mlp",
            num_layers=num_layers,
            dropout=dropout,
            edge_features_dim=edge_channels,
        )
        
        # Edge update network
        self.edge_net = nn.Sequential(
            nn.Linear(out_channels * 2 + edge_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, edge_channels),
        )
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_features: Optional[Tensor] = None,
        num_nodes: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Forward pass returning both node and edge updates.
        
        Returns:
            Tuple of (updated_node_features, updated_edge_features)
        """
        if num_nodes is None:
            num_nodes = x.shape[0]
        
        # Update nodes
        h_new = super().forward(x, edge_index, edge_features, num_nodes)
        
        # Update edges
        if edge_features is not None:
            edge_features_new = self._update_edges(x, edge_index, h_new, edge_features)
        else:
            edge_features_new = None
        
        return h_new, edge_features_new
    
    def _update_edges(
        self,
        x: Tensor,
        edge_index: Tensor,
        h_new: Tensor,
        edge_features: Tensor,
    ) -> Tensor:
        """Update edge features using updated node features."""
        src, dst = edge_index
        
        # Get updated node features
        h_src = h_new[src]
        h_dst = h_new[dst]
        
        # Concatenate [h_src, edge_features, h_dst]
        edge_input = torch.cat([h_src, edge_features, h_dst], dim=-1)
        
        return self.edge_net(edge_input)
