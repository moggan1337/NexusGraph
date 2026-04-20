"""
Knowledge Graph Embeddings
==========================
Implements TransE, DistMult, and RotatE models for knowledge graph completion.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, Dict
import math


class TransE(nn.Module):
    """
    TransE: Translating Embeddings for Modeling Multi-relational Data.
    
    Represents relations as translations: h + r ≈ t
    
    Score function: -||h + r - t||_2
    
    Reference: "Translating Embeddings for Modeling Multi-relational Data"
    (Bordes et al., 2013)
    
    Args:
        num_entities: Number of entities
        num_relations: Number of relations
        embedding_dim: Embedding dimension
        margin: Margin for margin-based ranking loss
        norm: L-norm to use (1 or 2)
    """
    
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 100,
        margin: float = 1.0,
        norm: int = 2,
    ):
        super().__init__()
        
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.norm = norm
        
        # Entity and relation embeddings
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        
        # Initialize
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)
        
        # Normalize entity embeddings
        self._normalize()
    
    def _normalize(self):
        """Normalize entity embeddings."""
        self.entity_embedding.weight.data = F.normalize(
            self.entity_embedding.weight.data, p=2, dim=-1
        )
    
    def forward(
        self,
        head: Tensor,
        relation: Tensor,
        tail: Tensor,
    ) -> Tensor:
        """
        Compute TransE scores.
        
        Args:
            head: Head entity indices (batch_size,)
            relation: Relation indices (batch_size,)
            tail: Tail entity indices (batch_size,)
            
        Returns:
            Scores (lower is better)
        """
        # Get embeddings
        h = self.entity_embedding(head)
        r = self.relation_embedding(relation)
        t = self.entity_embedding(tail)
        
        # Translation
        scores = h + r - t
        
        # L-norm
        scores = torch.norm(scores, p=self.norm, dim=-1)
        
        return scores
    
    def score_triplets(
        self,
        head: Tensor,
        relation: Tensor,
        tail: Tensor,
    ) -> Tensor:
        """Compute triplet scores (alias for forward)."""
        return -self.forward(head, relation, tail)  # Negative for ranking
    
    def ranking_loss(
        self,
        positive_triplets: Tensor,
        negative_triplets: Tensor,
    ) -> Tensor:
        """
        Compute margin-based ranking loss.
        
        Args:
            positive_triplets: (head, relation, tail) tensor
            negative_triplets: (head, relation, tail) tensor
            
        Returns:
            Ranking loss
        """
        pos_head, pos_rel, pos_tail = positive_triplets[:, 0], positive_triplets[:, 1], positive_triplets[:, 2]
        neg_head, neg_rel, neg_tail = negative_triplets[:, 0], negative_triplets[:, 1], negative_triplets[:, 2]
        
        pos_scores = self.forward(pos_head.long(), pos_rel.long(), pos_tail.long())
        neg_scores = self.forward(neg_head.long(), neg_rel.long(), neg_tail.long())
        
        loss = torch.relu(self.margin + pos_scores - neg_scores)
        
        return loss.mean()
    
    def __repr__(self) -> str:
        return f"TransE(num_entities={self.num_entities}, num_relations={self.num_relations}, dim={self.embedding_dim})"


class DistMult(nn.Module):
    """
    DistMult: A Multiplicative Bilinear Graph Embedding Model.
    
    Represents relations as diagonal matrices: h^T W_r t
    
    Score function: <h, r, t> = h_i * r_i * t_i summed over i
    
    Reference: "Embedding Entities and Relations for Learning and Inference"
    (Yang et al., 2015)
    
    Args:
        num_entities: Number of entities
        num_relations: Number of relations
        embedding_dim: Embedding dimension
    """
    
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 100,
    ):
        super().__init__()
        
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        
        # Entity embeddings
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        
        # Relation embeddings (diagonal matrices)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        
        # Initialize
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)
    
    def forward(
        self,
        head: Tensor,
        relation: Tensor,
        tail: Tensor,
    ) -> Tensor:
        """
        Compute DistMult scores.
        
        Args:
            head: Head entity indices
            relation: Relation indices
            tail: Tail entity indices
            
        Returns:
            Scores (higher is better)
        """
        h = self.entity_embedding(head)
        r = self.relation_embedding(relation)
        t = self.entity_embedding(tail)
        
        # Element-wise product and sum
        scores = torch.sum(h * r * t, dim=-1)
        
        return scores
    
    def score_triplets(self, head: Tensor, relation: Tensor, tail: Tensor) -> Tensor:
        """Score triplets."""
        return self.forward(head, relation, tail)
    
    def get_score_matrix(self, relation: Tensor) -> Tensor:
        """
        Get relation-specific score matrix.
        
        Returns:
            Diagonal matrix W_r
        """
        r = self.relation_embedding(relation)
        return torch.diag(r)
    
    def __repr__(self) -> str:
        return f"DistMult(num_entities={self.num_entities}, num_relations={self.num_relations}, dim={self.embedding_dim})"


class RotatE(nn.Module):
    """
    RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space.
    
    Represents relations as rotations in complex space: h * r ≈ t
    
    Score function: -||h ∘ r - t||_2
    
    Reference: "RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space"
    (Sun et al., 2019)
    
    Args:
        num_entities: Number of entities
        num_relations: Number of relations
        embedding_dim: Embedding dimension (will be doubled for complex)
        margin: Margin for ranking loss
        epsilon: Small value for numerical stability
    """
    
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 500,
        margin: float = 6.0,
        epsilon: float = 1e-12,
    ):
        super().__init__()
        
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.epsilon = epsilon
        
        # Complex embeddings: real and imaginary parts
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim * 2)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        
        # Initialize
        nn.init.uniform_(self.entity_embedding.weight, -1, 1)
        nn.init.uniform_(self.relation_embedding.weight, -1, 1)
    
    def _normalize_phases(self):
        """Normalize relation embeddings to unit circle."""
        r = self.relation_embedding.weight
        r_norm = torch.norm(r, p=2, dim=-1, keepdim=True)
        self.relation_embedding.weight.data = r / (r_norm + self.epsilon)
    
    def forward(
        self,
        head: Tensor,
        relation: Tensor,
        tail: Tensor,
    ) -> Tensor:
        """
        Compute RotatE scores.
        
        Args:
            head: Head entity indices
            relation: Relation indices
            tail: Tail entity indices
            
        Returns:
            Scores (lower is better for distance)
        """
        # Get embeddings
        h = self.entity_embedding(head)
        r = self.relation_embedding(relation)
        t = self.entity_embedding(tail)
        
        # Split into real and imaginary parts
        h_real, h_imag = h[..., :self.embedding_dim], h[..., self.embedding_dim:]
        t_real, t_imag = t[..., :self.embedding_dim], t[..., self.embedding_dim:]
        
        # Rotation
        r_pi = r * math.pi
        
        # Complex multiplication: h * exp(r) = h * (cos(r) + i*sin(r))
        h_real_rot = h_real * torch.cos(r_pi) - h_imag * torch.sin(r_pi)
        h_imag_rot = h_real * torch.sin(r_pi) + h_imag * torch.cos(r_pi)
        
        # Distance
        diff_real = h_real_rot - t_real
        diff_imag = h_imag_rot - t_imag
        
        scores = torch.sqrt(diff_real ** 2 + diff_imag ** 2 + self.epsilon)
        scores = torch.sum(scores, dim=-1)
        
        return scores
    
    def score_triplets(self, head: Tensor, relation: Tensor, tail: Tensor) -> Tensor:
        """Score triplets."""
        return -self.forward(head, relation, tail)  # Negative for ranking
    
    def ranking_loss(
        self,
        positive_triplets: Tensor,
        negative_triplets: Tensor,
        adversarial: bool = True,
    ) -> Tensor:
        """
        Compute self-adversarial negative sampling loss.
        
        Args:
            positive_triplets: Positive triplets
            negative_triplets: Negative triplets
            adversarial: Whether to use adversarial negative sampling
        """
        pos_head, pos_rel, pos_tail = positive_triplets[:, 0], positive_triplets[:, 1], positive_triplets[:, 2]
        neg_head, neg_rel, neg_tail = negative_triplets[:, 0], negative_triplets[:, 1], negative_triplets[:, 2]
        
        # Positive scores
        pos_scores = self.forward(pos_head.long(), pos_rel.long(), pos_tail.long())
        
        # Negative scores
        neg_scores = self.forward(neg_head.long(), neg_rel.long(), neg_tail.long())
        
        if adversarial:
            # Self-adversarial weighting
            weights = F.softmax(neg_scores.detach(), dim=-1)
            neg_scores_weighted = weights * F.relu(self.margin - pos_scores.unsqueeze(-1) + neg_scores)
            loss = (F.relu(self.margin + pos_scores - neg_scores) + 
                   neg_scores_weighted.mean(dim=-1))
        else:
            loss = F.relu(self.margin + pos_scores - neg_scores)
        
        return loss.mean()
    
    def __repr__(self) -> str:
        return f"RotatE(num_entities={self.num_entities}, num_relations={self.num_relations}, dim={self.embedding_dim})"


class ComplEx(nn.Module):
    """
    ComplEx: Complex Embeddings for Simple Link Prediction.
    
    Uses complex-valued embeddings with Hermitian product: Re(<h, r, conj(t)>)
    
    Reference: "Complex Embeddings for Simple Link Prediction"
    (Trouillon et al., 2016)
    
    Args:
        num_entities: Number of entities
        num_relations: Number of relations
        embedding_dim: Embedding dimension
    """
    
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 100,
    ):
        super().__init__()
        
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        
        # Complex embeddings
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim * 2)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim * 2)
        
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)
    
    def forward(
        self,
        head: Tensor,
        relation: Tensor,
        tail: Tensor,
    ) -> Tensor:
        """Compute ComplEx scores."""
        h = self.entity_embedding(head)
        r = self.relation_embedding(relation)
        t = self.entity_embedding(tail)
        
        # Split into real and imaginary parts
        h_real, h_imag = h[..., :self.embedding_dim], h[..., self.embedding_dim:]
        r_real, r_imag = r[..., :self.embedding_dim], r[..., self.embedding_dim:]
        t_real, t_imag = t[..., :self.embedding_dim], t[..., self.embedding_dim:]
        
        # Complex scoring: Re(<h, r, conj(t)>)
        # = Re((h_real + ih_imag) * (r_real + ir_imag) * (t_real - it_imag))
        real = h_real * r_real * t_real + h_imag * r_real * t_imag + h_real * r_imag * t_imag - h_imag * r_imag * t_real
        imag = h_real * r_real * t_imag - h_imag * r_real * t_real + h_real * r_imag * t_real + h_imag * r_imag * t_imag
        
        scores = torch.sum(real + imag, dim=-1)
        
        return scores
    
    def score_triplets(self, head: Tensor, relation: Tensor, tail: Tensor) -> Tensor:
        return self.forward(head, relation, tail)


class SimplE(nn.Module):
    """
    SimplE: SimplE Embedding for Link Prediction.
    
    Uses averaged scores from head-to-tail and tail-to-head predictions.
    
    Reference: "SimplE Embedding for Link Prediction in Knowledge Graphs"
    (Kazemi & Poole, 2018)
    """
    
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 100,
    ):
        super().__init__()
        
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        
        # Separate embeddings for head and tail
        self.entity_embedding_head = nn.Embedding(num_entities, embedding_dim)
        self.entity_embedding_tail = nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        self.relation_inverse = nn.Embedding(num_relations, embedding_dim)
        
        nn.init.xavier_uniform_(self.entity_embedding_head.weight)
        nn.init.xavier_uniform_(self.entity_embedding_tail.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)
        nn.init.xavier_uniform_(self.relation_inverse.weight)
    
    def forward(
        self,
        head: Tensor,
        relation: Tensor,
        tail: Tensor,
    ) -> Tensor:
        """Compute SimplE scores."""
        h_head = self.entity_embedding_head(head)
        h_tail = self.entity_embedding_tail(tail)
        r = self.relation_embedding(relation)
        r_inv = self.relation_inverse(relation)
        
        # Forward score: h_head * r * h_tail
        score_forward = torch.sum(h_head * r * h_tail, dim=-1)
        
        # Backward score: h_tail * r_inv * h_head
        score_backward = torch.sum(h_tail * r_inv * h_head, dim=-1)
        
        return (score_forward + score_backward) / 2
    
    def score_triplets(self, head: Tensor, relation: Tensor, tail: Tensor) -> Tensor:
        return self.forward(head, relation, tail)
