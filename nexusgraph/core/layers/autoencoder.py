"""
Graph Autoencoder Convolutional Layer
======================================
Layers for graph autoencoders including variational graph autoencoders.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, Callable
import math


class GraphAutoencoderConv(nn.Module):
    """
    Graph Convolutional Layer for Autoencoders.
    
    Used in both encoder and decoder parts of graph autoencoders.
    Supports both deterministic and variational variants.
    
    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension
        activation: Activation function
        batch_norm: Whether to use batch normalization
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: Optional[Callable] = F.relu,
        batch_norm: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Linear transformation
        self.lin = nn.Linear(in_channels, out_channels)
        
        # Batch normalization
        self.bn = nn.BatchNorm1d(out_channels) if batch_norm else None
        
        # Activation and dropout
        self.activation = activation
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: Optional[int] = None,
    ) -> Tensor:
        """Forward pass with graph convolution."""
        if num_nodes is None:
            num_nodes = x.shape[0]
        
        # Linear transformation
        x = self.lin(x)
        
        # Graph convolution (simplified GCN-style)
        x = self._propagate(edge_index, x, num_nodes)
        
        # Batch normalization
        if self.bn is not None:
            x = self.bn(x)
        
        # Activation and dropout
        if self.activation is not None:
            x = self.activation(x)
        
        return self.dropout(x)
    
    def _propagate(self, edge_index: Tensor, x: Tensor, num_nodes: int) -> Tensor:
        """Simple mean aggregation."""
        src, dst = edge_index
        
        # Normalization
        degree = torch.zeros(num_nodes, device=x.device)
        degree.scatter_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
        norm = 1.0 / (degree[dst] + 1e-8)
        
        # Aggregate
        out = torch.zeros_like(x)
        messages = x[src] * norm.unsqueeze(-1)
        out = out.scatter_add_(0, dst.unsqueeze(-1).expand_as(messages), messages)
        
        return out


class VariationalGraphConv(nn.Module):
    """
    Variational Graph Convolutional Layer.
    
    Returns both mean and log-variance for VAE formulation.
    
    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension (per mu/logvar)
        activation: Activation function
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: Optional[Callable] = F.relu,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.mu_conv = GraphAutoencoderConv(in_channels, out_channels, activation)
        self.logvar_conv = GraphAutoencoderConv(in_channels, out_channels, activation)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        num_nodes: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Returns (mu, logvar) for VAE reparameterization."""
        mu = self.mu_conv(x, edge_index, num_nodes)
        logvar = self.logvar_conv(x, edge_index, num_nodes)
        
        return mu, logvar


class InnerProductDecoder(nn.Module):
    """
    Inner Product Decoder for Graph Autoencoders.
    
    Computes edge probabilities as: σ(z_i^T z_j)
    
    Args:
        activation: Final activation function
        sigmoid: Whether to apply sigmoid
    """
    
    def __init__(
        self,
        activation: Optional[Callable] = None,
        sigmoid: bool = True,
    ):
        super().__init__()
        self.activation = activation
        self.sigmoid = sigmoid
    
    def forward(
        self,
        z: Tensor,
        edge_index: Optional[Tensor] = None,
        sigmoid: bool = True,
    ) -> Tensor:
        """
        Decode embeddings.
        
        Args:
            z: Node embeddings (N x hidden_dim)
            edge_index: Optional edge index for sparse output
            sigmoid: Apply sigmoid activation
            
        Returns:
            Reconstructed adjacency or edge probabilities
        """
        # Inner product: z @ z^T
        adj = torch.matmul(z, z.T)
        
        if sigmoid:
            adj = torch.sigmoid(adj)
        
        if self.activation is not None:
            adj = self.activation(adj)
        
        if edge_index is not None:
            src, dst = edge_index
            return adj[src, dst]
        
        return adj
    
    def recon_loss(
        self,
        z: Tensor,
        edge_index: Tensor,
        neg_edge_index: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute reconstruction loss.
        
        Args:
            z: Node embeddings
            edge_index: Positive edges
            neg_edge_index: Negative edges (optional)
            
        Returns:
            Binary cross-entropy loss
        """
        pos_score = self.forward(z, edge_index, sigmoid=True)
        pos_loss = F.binary_cross_entropy(pos_score, torch.ones_like(pos_score))
        
        if neg_edge_index is not None:
            neg_score = self.forward(z, neg_edge_index, sigmoid=True)
            neg_loss = F.binary_cross_entropy(neg_score, torch.zeros_like(neg_score))
            return pos_loss + neg_loss
        
        return pos_loss


class DistMultDecoder(nn.Module):
    """
    DistMult-style Decoder.
    
    Computes: σ(z_i^T R_k z_j) where R_k is a relation-specific diagonal matrix.
    """
    
    def __init__(
        self,
        num_relations: int,
        embedding_dim: int,
    ):
        super().__init__()
        
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        
        # Relation embeddings (diagonal matrices)
        self.rel_embeddings = nn.Parameter(torch.Tensor(num_relations, embedding_dim))
        nn.init.xavier_uniform_(self.rel_embeddings)
    
    def forward(
        self,
        z: Tensor,
        edge_index: Tensor,
        rel_types: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Decode with relation types.
        
        Args:
            z: Node embeddings (N x embedding_dim)
            edge_index: Edge indices (2 x E)
            rel_types: Relation type for each edge (E,)
            
        Returns:
            Edge scores
        """
        src, dst = edge_index
        
        # Get node embeddings
        z_src = z[src]
        z_dst = z[dst]
        
        if rel_types is not None:
            # Relation-specific scoring
            r = self.rel_embeddings[rel_types]
            scores = torch.sum(z_src * r * z_dst, dim=-1)
        else:
            # Homogeneous graph
            scores = torch.sum(z_src * z_dst, dim=-1)
        
        return torch.sigmoid(scores)
    
    def multi_relation_loss(
        self,
        z: Tensor,
        edge_index: Tensor,
        rel_types: Tensor,
        neg_edge_index: Optional[Tensor] = None,
        neg_rel_types: Optional[Tensor] = None,
    ) -> Tensor:
        """Loss for multi-relational graph."""
        pos_score = self.forward(z, edge_index, rel_types)
        pos_loss = F.binary_cross_entropy(pos_score, torch.ones_like(pos_score))
        
        if neg_edge_index is not None:
            neg_score = self.forward(z, neg_edge_index, 
                                     neg_rel_types if neg_rel_types is not None else None)
            neg_loss = F.binary_cross_entropy(neg_score, torch.zeros_like(neg_score))
            return pos_loss + neg_loss
        
        return pos_loss


class BilinearDecoder(nn.Module):
    """
    Bilinear Decoder for Link Prediction.
    
    Computes: σ(z_i^T W_k z_j) with full relation matrices.
    """
    
    def __init__(
        self,
        num_relations: int,
        embedding_dim: int,
    ):
        super().__init__()
        
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        
        # Full bilinear matrices
        self.W = nn.Parameter(torch.Tensor(num_relations, embedding_dim, embedding_dim))
        nn.init.xavier_uniform_(self.W)
    
    def forward(
        self,
        z: Tensor,
        edge_index: Tensor,
        rel_types: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward with full bilinear transforms."""
        src, dst = edge_index
        
        z_src = z[src]
        z_dst = z[dst]
        
        if rel_types is not None:
            W = self.W[rel_types]
            scores = torch.einsum('ij,ijk,ik->i', z_src, W, z_dst)
        else:
            W = self.W[0]
            scores = torch.einsum('ij,jk,ik->i', z_src, W, z_dst)
        
        return torch.sigmoid(scores)


class ComplementDotDecoder(nn.Module):
    """
    Complement Dot Product Decoder.
    
    Uses complement dot product for improved link prediction.
    """
    
    def __init__(self, embedding_dim: int, num_classes: int = 2):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
    
    def forward(self, z: Tensor, edge_index: Tensor) -> Tensor:
        """Forward pass."""
        src, dst = edge_index
        
        # Complement dot product
        z_src = 1 - z[src]
        z_dst = z[dst]
        
        return torch.sum(z_src * z_dst, dim=-1)


class GraphAutoEncoder(nn.Module):
    """
    Complete Graph Autoencoder Model.
    
    Combines encoder and decoder for end-to-end training.
    
    Args:
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimension
        out_channels: Latent embedding dimension
        num_layers: Number of GCN layers
        dropout: Dropout probability
        use_vgae: Whether to use variational autoencoder
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        use_vgae: bool = False,
    ):
        super().__init__()
        
        self.use_vgae = use_vgae
        
        # Encoder
        self.encoder = nn.ModuleList()
        
        # First layer
        self.encoder.append(GraphAutoencoderConv(
            in_channels, hidden_channels, dropout=dropout
        ))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.encoder.append(GraphAutoencoderConv(
                hidden_channels, hidden_channels, dropout=dropout
            ))
        
        # Latent layer
        if use_vgae:
            self.latent_mu = GraphAutoencoderConv(hidden_channels, out_channels, batch_norm=False)
            self.latent_logvar = GraphAutoencoderConv(hidden_channels, out_channels, batch_norm=False)
        else:
            self.encoder.append(GraphAutoencoderConv(
                hidden_channels, out_channels, batch_norm=False
            ))
        
        # Decoder
        self.decoder = InnerProductDecoder()
        
        # KL divergence weight for VAE
        self.kl_weight = 1.0
    
    def encode(self, x: Tensor, edge_index: Tensor) -> Tensor | Tuple[Tensor, Tensor]:
        """Encode node features to embeddings."""
        h = x
        
        for i, layer in enumerate(self.encoder):
            h = layer(h, edge_index)
        
        if self.use_vgae:
            mu = self.latent_mu(h, edge_index)
            logvar = self.latent_logvar(h, edge_index)
            return mu, logvar
        
        return h
    
    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """Reparameterization trick for VAE."""
        if self.training:
            std = torch.exp(logvar / 2)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu
    
    def decode(self, z: Tensor, edge_index: Tensor) -> Tensor:
        """Decode embeddings to edge predictions."""
        return self.decoder(z, edge_index)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_index_train: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """
        Full forward pass.
        
        Returns:
            Tuple of (reconstructed edges, embeddings, KL loss if VAE)
        """
        if self.use_vgae:
            mu, logvar = self.encode(x, edge_index)
            z = self.reparameterize(mu, logvar)
            
            if edge_index_train is not None:
                recon = self.decode(z, edge_index_train)
            else:
                recon = self.decode(z, edge_index)
            
            kl = self._kl_loss(mu, logvar)
            return recon, z, kl
        
        z = self.encode(x, edge_index)
        
        if edge_index_train is not None:
            recon = self.decode(z, edge_index_train)
        else:
            recon = self.decode(z, edge_index)
        
        return recon, z, None
    
    def _kl_loss(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """Compute KL divergence loss."""
        return -0.5 * torch.mean(
            torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        )
    
    def recon_loss(
        self,
        x: Tensor,
        edge_index: Tensor,
        neg_edge_index: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute reconstruction loss."""
        if self.use_vgae:
            mu, logvar = self.encode(x, edge_index)
            z = self.reparameterize(mu, logvar)
        else:
            z = self.encode(x, edge_index)
        
        return self.decoder.recon_loss(z, edge_index, neg_edge_index)
