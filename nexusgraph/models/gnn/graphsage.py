"""
GraphSAGE Model
===============
Complete GraphSAGE model with various aggregator options.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, List, Callable, Dict
from nexusgraph.core.layers import GraphSAGEConv


class GraphSAGENet(nn.Module):
    """
    GraphSAGE Network for node classification.
    
    Features:
        - Multiple aggregator options (mean, max, min, sum, LSTM, attention, pool)
        - Optional concatenation of self and neighbor features
        - Flexible architecture for various graph sizes
    
    Args:
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimension
        out_channels: Output dimension (number of classes)
        num_layers: Number of GraphSAGE layers
        aggregator: Aggregation function ('mean', 'max', 'min', 'sum', 'lstm', 'attention', 'pool')
        dropout: Dropout probability
        use_cached: Whether to use cached aggregations
        batch_norm: Whether to use batch normalization
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        aggregator: str = 'mean',
        dropout: float = 0.5,
        use_cached: bool = False,
        batch_norm: bool = True,
        normalize: bool = False,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.aggregator = aggregator
        self.dropout = dropout
        
        # Build layers
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList() if batch_norm else None
        
        # First layer
        self.convs.append(GraphSAGEConv(
            in_channels,
            hidden_channels,
            aggregator=aggregator,
            normalize=normalize,
        ))
        if batch_norm:
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GraphSAGEConv(
                hidden_channels,
                hidden_channels,
                aggregator=aggregator,
                normalize=normalize,
            ))
            if batch_norm:
                self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # Output layer
        self.convs.append(GraphSAGEConv(
            hidden_channels,
            out_channels,
            aggregator=aggregator,
            activation=None,
            normalize=False,
        ))
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features (num_nodes x in_channels)
            edge_index: Edge connectivity (2 x num_edges)
            edge_weight: Optional edge weights
            
        Returns:
            Node logits (num_nodes x out_channels)
        """
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index, edge_weight=edge_weight)
            
            if self.bns is not None:
                x = self.bns[i](x)
            
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Final layer
        x = self.convs[-1](x, edge_index, edge_weight=edge_weight)
        
        return x
    
    def forward_with_embeddings(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Forward pass returning intermediate embeddings."""
        embeddings = []
        
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index, edge_weight=edge_weight)
            
            if self.bns is not None:
                x = self.bns[i](x)
            
            x = F.relu(x)
            embeddings.append(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        logits = self.convs[-1](x, edge_index, edge_weight=edge_weight)
        embeddings.append(logits)
        
        return {
            'logits': logits,
            'embeddings': logits,
            'all_embeddings': embeddings,
        }
    
    def predict(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Predict class labels."""
        logits = self.forward(x, edge_index)
        return logits.argmax(dim=-1)
    
    def __repr__(self) -> str:
        return (f"GraphSAGENet(in={self.in_channels}, hidden={self.hidden_channels}, "
                f"out={self.out_channels}, layers={self.num_layers}, "
                f"aggregator='{self.aggregator}')")


class MiniBatchGraphSAGE(nn.Module):
    """
    GraphSAGE for mini-batch training with pre-computed neighbors.
    
    Useful for very large graphs where full-graph computation is infeasible.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        aggregator: str = 'mean',
        dropout: float = 0.5,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.aggregator = aggregator
        
        # Build layers
        self.convs = nn.ModuleList()
        
        self.convs.append(GraphSAGEConv(
            in_channels,
            hidden_channels,
            aggregator=aggregator,
        ))
        
        for _ in range(num_layers - 2):
            self.convs.append(GraphSAGEConv(
                hidden_channels,
                hidden_channels,
                aggregator=aggregator,
            ))
        
        self.convs.append(GraphSAGEConv(
            hidden_channels,
            out_channels,
            aggregator=aggregator,
            activation=None,
        ))
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        edge_index_list: List[Tensor],
    ) -> Tensor:
        """
        Forward pass with pre-sampled edges.
        
        Args:
            x: Node features for batch
            edge_index_list: List of edge indices per layer
        """
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index_list[i])
            x = F.relu(x)
            x = self.dropout(x)
        
        x = self.convs[-1](x, edge_index_list[-1])
        
        return x


class HinSAGE(nn.Module):
    """
    Heterogeneous GraphSAGE (HinSAGE) for heterogeneous graphs.
    
    Processes different node types with type-specific embeddings and aggregators.
    """
    
    def __init__(
        self,
        in_channels_dict: Dict[str, int],
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()
        
        self.in_channels_dict = in_channels_dict
        self.hidden_channels = hidden_channels
        self.node_types = list(in_channels_dict.keys())
        
        # Type-specific input embeddings
        self.input_embeddings = nn.ModuleDict()
        for node_type, dim in in_channels_dict.items():
            self.input_embeddings[node_type] = nn.Linear(dim, hidden_channels)
        
        # GraphSAGE layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                GraphSAGEConv(hidden_channels, hidden_channels, aggregator='mean')
            )
        
        # Output projection
        self.out_proj = nn.Linear(hidden_channels, out_channels)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x_dict: Dict[str, Tensor],
        edge_index_dict: Dict[tuple, Tensor],
        node_type: str = 'default',
    ) -> Tensor:
        """
        Forward pass for heterogeneous graph.
        
        Args:
            x_dict: Dictionary of node features by type
            edge_index_dict: Dictionary of edge indices by edge type
            node_type: Target node type for prediction
        """
        # Project input features
        h_dict = {}
        for node_type, x in x_dict.items():
            if node_type in self.input_embeddings:
                h_dict[node_type] = F.relu(self.input_embeddings[node_type](x))
            else:
                h_dict[node_type] = x
        
        # Message passing
        for conv in self.convs[:-1]:
            # Aggregate from all neighbor types
            h_aggregated = {}
            
            for edge_type, edge_index in edge_index_dict.items():
                src_type, rel_type, dst_type = edge_type
                
                if dst_type in h_dict:
                    h_new = conv(
                        h_dict.get(src_type, h_dict[dst_type]),
                        edge_index,
                    )
                    if dst_type not in h_aggregated:
                        h_aggregated[dst_type] = []
                    h_aggregated[dst_type].append(h_new)
            
            # Combine aggregated features
            for node_type in h_dict:
                if node_type in h_aggregated:
                    h_dict[node_type] = torch.stack(h_aggregated[node_type]).mean(dim=0)
            
            # Apply activation and dropout
            for node_type in h_dict:
                h_dict[node_type] = F.relu(h_dict[node_type])
                h_dict[node_type] = self.dropout(h_dict[node_type])
        
        # Final layer
        h_dict[node_type] = self.convs[-1](
            h_dict[node_type],
            list(edge_index_dict.values())[0],
        )
        
        # Output projection
        out = self.out_proj(h_dict[node_type])
        
        return out


class DecagonGraphSAGE(nn.Module):
    """
    Decagon-style model for multi-relational graphs.
    
    Uses relation-specific aggregators for link prediction in multiplex graphs.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_relations: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_relations = num_relations
        
        # Relation-specific transformations
        self.rel_transforms = nn.ModuleDict()
        for rel_id in range(num_relations):
            self.rel_transforms[str(rel_id)] = nn.Linear(in_channels, hidden_channels)
        
        # GraphSAGE layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                GraphSAGEConv(hidden_channels, hidden_channels, aggregator='mean')
            )
        
        self.output_proj = nn.Linear(hidden_channels, out_channels)
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        edge_index_dict: Dict[int, Tensor],
    ) -> Dict[str, Tensor]:
        """
        Forward pass for multi-relational graph.
        
        Args:
            x: Node features
            edge_index_dict: Dictionary mapping relation ID to edge indices
            
        Returns:
            Dictionary of embeddings and scores
        """
        # Initialize hidden states
        h = x
        
        # Apply relation-specific transformations
        h_dict = {}
        for rel_id, edge_index in edge_index_dict.items():
            rel_key = str(rel_id)
            if rel_key not in h_dict:
                h_dict[rel_key] = self.rel_transforms[rel_key](h)
        
        # Average over relations
        h = torch.stack(h_dict.values()).mean(dim=0)
        h = F.relu(h)
        
        # Message passing
        for conv in self.convs[:-1]:
            aggregated = []
            
            for edge_index in edge_index_dict.values():
                agg = conv(h, edge_index)
                aggregated.append(agg)
            
            h = torch.stack(aggregated).mean(dim=0)
            h = F.relu(h)
            h = self.dropout(h)
        
        # Output
        embeddings = self.output_proj(h)
        
        return {
            'embeddings': embeddings,
            'hidden': h,
        }
