"""
Variational Graph Autoencoder (VGAE)
=====================================
Graph autoencoder for unsupervised learning and link prediction.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, Dict
from nexusgraph.core.layers import GraphAutoencoderConv, VariationalGraphConv
from nexusgraph.core.layers.autoencoder import InnerProductDecoder, DistMultDecoder


class VGAE(nn.Module):
    """
    Variational Graph Autoencoder.
    
    Encoder: GCN → μ, σ (variational)
    Decoder: Inner product
    
    Reference: "Variational Graph Auto-Encoders" (Kipf & Welling, 2016)
    
    Args:
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimension
        out_channels: Latent embedding dimension
        num_layers: Number of GCN layers in encoder
        dropout: Dropout probability
        use_bias: Whether to use bias in GCN
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.0,
        use_bias: bool = True,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        
        # Build encoder
        self.encoder = nn.ModuleList()
        
        # First layers
        self.encoder.append(GraphAutoencoderConv(
            in_channels,
            hidden_channels,
            activation=F.relu,
            batch_norm=True,
            dropout=dropout,
        ))
        
        # Variational layers
        self.mu_conv = GraphAutoencoderConv(
            hidden_channels,
            out_channels,
            activation=None,
            batch_norm=False,
            dropout=dropout,
        )
        
        self.logvar_conv = GraphAutoencoderConv(
            hidden_channels,
            out_channels,
            activation=None,
            batch_norm=False,
            dropout=dropout,
        )
        
        # Decoder
        self.decoder = InnerProductDecoder(sigmoid=True)
        
        self.dropout = nn.Dropout(dropout)
    
    def encode(
        self,
        x: Tensor,
        edge_index: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """
        Encode node features to latent space.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            
        Returns:
            Tuple of (mean, log_variance)
        """
        h = x
        
        for i, conv in enumerate(self.encoder):
            h = conv(h, edge_index)
            if i < len(self.encoder) - 1:
                h = F.relu(h)
                h = self.dropout(h)
        
        # Get mu and logvar
        mu = self.mu_conv(h, edge_index)
        logvar = self.logvar_conv(h, edge_index)
        
        return mu, logvar
    
    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """
        Reparameterization trick.
        
        Args:
            mu: Mean
            logvar: Log variance
            
        Returns:
            Sampled latent embeddings
        """
        if self.training:
            std = torch.exp(logvar / 2)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu
    
    def decode(self, z: Tensor, edge_index: Tensor) -> Tensor:
        """
        Decode embeddings to edge predictions.
        
        Args:
            z: Latent embeddings
            edge_index: Edge indices
            
        Returns:
            Edge probabilities
        """
        return self.decoder(z, edge_index)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_index_train: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """
        Full forward pass.
        
        Args:
            x: Node features
            edge_index: All edges
            edge_index_train: Training edges for reconstruction
            
        Returns:
            Tuple of (reconstructed edges, embeddings, KL loss)
        """
        # Encode
        mu, logvar = self.encode(x, edge_index)
        z = self.reparameterize(mu, logvar)
        
        # Decode
        decode_edges = edge_index_train if edge_index_train is not None else edge_index
        recon = self.decode(z, decode_edges)
        
        # Compute KL divergence
        kl = self._kl_loss(mu, logvar)
        
        return recon, z, kl
    
    def _kl_loss(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """Compute KL divergence between N(μ, Σ) and N(0, I)."""
        return -0.5 * torch.mean(
            torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        )
    
    def recon_loss(
        self,
        x: Tensor,
        edge_index: Tensor,
        neg_edge_index: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute reconstruction loss.
        
        Args:
            x: Node features
            edge_index: Positive edges
            neg_edge_index: Negative edges (optional)
            
        Returns:
            Reconstruction loss
        """
        mu, logvar = self.encode(x, edge_index)
        z = self.reparameterize(mu, logvar)
        
        pos_loss = F.binary_cross_entropy(
            self.decode(z, edge_index),
            torch.ones(edge_index.shape[1], device=x.device)
        )
        
        if neg_edge_index is not None:
            neg_loss = F.binary_cross_entropy(
                self.decode(z, neg_edge_index),
                torch.zeros(neg_edge_index.shape[1], device=x.device)
            )
            return pos_loss + neg_loss
        
        return pos_loss
    
    def get_embeddings(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Get node embeddings (deterministic)."""
        mu, _ = self.encode(x, edge_index)
        return mu
    
    def __repr__(self) -> str:
        return (f"VGAE(in={self.in_channels}, hidden={self.hidden_channels}, "
                f"out={self.out_channels})")


class GAE(nn.Module):
    """
    Graph Autoencoder (non-variational version of VGAE).
    
    Args:
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimension
        out_channels: Latent embedding dimension
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.encoder = nn.Sequential(
            GraphAutoencoderConv(in_channels, hidden_channels, activation=F.relu),
            GraphAutoencoderConv(hidden_channels, out_channels, activation=None),
        )
        
        self.decoder = InnerProductDecoder(sigmoid=True)
    
    def encode(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Encode to latent space."""
        return self.encoder(x, edge_index)
    
    def decode(self, z: Tensor, edge_index: Tensor) -> Tensor:
        """Decode from latent space."""
        return self.decoder(z, edge_index)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
    ) -> Tensor:
        """Forward pass."""
        z = self.encode(x, edge_index)
        return self.decode(z, edge_index)
    
    def get_embeddings(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Get node embeddings."""
        return self.encode(x, edge_index)


class MultiRelationalVGAE(nn.Module):
    """
    Variational Graph Autoencoder for multi-relational graphs.
    
    Args:
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimension
        out_channels: Latent embedding dimension
        num_relations: Number of relation types
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_relations: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.num_relations = num_relations
        
        # Encoder
        self.encoder = nn.Sequential(
            GraphAutoencoderConv(in_channels, hidden_channels, activation=F.relu),
            GraphAutoencoderConv(hidden_channels, out_channels, activation=None),
        )
        
        # Relation-specific decoders
        self.decoders = nn.ModuleDict()
        for rel_id in range(num_relations):
            self.decoders[str(rel_id)] = DistMultDecoder(num_relations, out_channels)
    
    def encode(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Encode node features."""
        return self.encoder(x, edge_index)
    
    def decode(
        self,
        z: Tensor,
        edge_index: Tensor,
        relation: Tensor,
    ) -> Tensor:
        """Decode with relation types."""
        return self.decoders[str(relation[0].item())].forward(z, edge_index, relation)


class GraphInfoMax(VGAE):
    """
    Graph InfoMax for self-supervised learning.
    
    Combines VAE with mutual information maximization.
    
    Reference: "Deep Graph Infomax" (Veličković et al., 2019)
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__(in_channels, hidden_channels, out_channels, num_layers, dropout)
        
        # Discriminator for mutual information
        self.discriminator = nn.Bilinear(out_channels, out_channels, 1)
        
        # Summary projection
        self.summary_proj = nn.Sequential(
            nn.Linear(out_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Full forward pass.
        
        Returns:
            Tuple of (recon, z, kl_loss, mi_loss)
        """
        mu, logvar = self.encode(x, edge_index)
        z = self.reparameterize(mu, logvar)
        
        # Summary vector
        s = torch.sigmoid(self.summary_proj(z.mean(dim=0, keepdim=True)))
        s = s.expand_as(z)
        
        # Positive pairs
        pos_score = self.discriminator(z, s, torch.ones(z.shape[0], 1, device=z.device))
        
        # Negative pairs (shuffled)
        z_shuffled = z[torch.randperm(z.shape[0])]
        neg_score = self.discriminator(z_shuffled, s, torch.ones(z.shape[0], 1, device=z.device))
        
        # MI loss (Jensen-Shannon divergence)
        mi_loss = self._contrastive_loss(pos_score, neg_score)
        
        # Reconstruction and KL
        recon = self.decode(z, edge_index)
        kl = self._kl_loss(mu, logvar)
        
        return recon, z, kl, mi_loss
    
    def _contrastive_loss(self, pos: Tensor, neg: Tensor) -> Tensor:
        """Compute contrastive loss for mutual information."""
        pos_loss = F.binary_cross_entropy_with_logits(pos, torch.ones_like(pos))
        neg_loss = F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg))
        return pos_loss + neg_loss
