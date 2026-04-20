"""
Utility Functions for NexusGraph
=================================
Common helper functions and decorators.
"""

from __future__ import annotations
import torch
import torch.nn as nn
from torch import Tensor
from typing import List, Dict, Tuple, Optional, Callable
import numpy as np
import scipy.sparse as sp
import random


def set_seed(seed: int):
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model: nn.Module) -> int:
    """
    Count trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_activation(name: str) -> nn.Module:
    """
    Get activation function by name.
    
    Args:
        name: Activation name
        
    Returns:
        Activation module
    """
    activations = {
        'relu': nn.ReLU(),
        'elu': nn.ELU(),
        'leaky_relu': nn.LeakyReLU(),
        'prelu': nn.PReLU(),
        'tanh': nn.Tanh(),
        'sigmoid': nn.Sigmoid(),
        'softmax': nn.Softmax(dim=-1),
        'log_softmax': nn.LogSoftmax(dim=-1),
        'selu': nn.SELU(),
        'gelu': nn.GELU(),
        'none': nn.Identity(),
    }
    
    return activations.get(name.lower(), nn.ReLU())


def sparse_to_torch(sparse: sp.spmatrix, device: Optional[torch.device] = None) -> torch.sparse.Tensor:
    """
    Convert scipy sparse matrix to PyTorch sparse tensor.
    
    Args:
        sparse: Scipy sparse matrix
        device: Target device
        
    Returns:
        PyTorch sparse tensor
    """
    sparse_coo = sparse.tocoo()
    
    indices = torch.from_numpy(
        np.vstack([sparse_coo.row, sparse_coo.col])
    ).long()
    
    values = torch.from_numpy(sparse_coo.data).float()
    size = sparse_coo.shape
    
    sparse_tensor = torch.sparse_coo_tensor(indices, values, size, device=device)
    
    return sparse_tensor.coalesce()


def torch_to_sparse(tensor: torch.sparse.Tensor) -> sp.spmatrix:
    """
    Convert PyTorch sparse tensor to scipy sparse matrix.
    
    Args:
        tensor: PyTorch sparse tensor
        
    Returns:
        Scipy sparse matrix
    """
    indices = tensor._indices().numpy()
    values = tensor._values().numpy()
    size = tensor.size()
    
    return sp.csr_matrix((values, (indices[0], indices[1])), shape=size)


def normalize_features(x: Tensor, p: int = 2) -> Tensor:
    """
    L2-normalize node features.
    
    Args:
        x: Node features
        p: Norm order (default: L2)
        
    Returns:
        Normalized features
    """
    norms = torch.norm(x, p=p, dim=-1, keepdim=True)
    norms = torch.where(norms == 0, torch.ones_like(norms), norms)
    return x / norms


def add_self_loops(edge_index: Tensor, num_nodes: int) -> Tensor:
    """
    Add self-loops to edge index.
    
    Args:
        edge_index: Edge connectivity
        num_nodes: Number of nodes
        
    Returns:
        Edge index with self-loops
    """
    loop_index = torch.arange(num_nodes, device=edge_index.device).unsqueeze(0).repeat(2, 1)
    return torch.cat([edge_index, loop_index], dim=1)


def remove_self_loops(edge_index: Tensor) -> Tuple[Tensor, Tensor]:
    """
    Remove self-loops from edge index.
    
    Args:
        edge_index: Edge connectivity
        
    Returns:
        Tuple of (edge_index, edge_weight)
    """
    mask = edge_index[0] != edge_index[1]
    return edge_index[:, mask], torch.ones(mask.sum(), device=edge_index.device)


def negative_sample(
    edge_index: Tensor,
    num_nodes: int,
    num_neg_samples: int,
) -> Tensor:
    """
    Sample negative edges.
    
    Args:
        edge_index: Positive edge indices
        num_nodes: Number of nodes
        num_neg_samples: Number of negative samples
        
    Returns:
        Negative edge indices
    """
    existing = set(map(tuple, edge_index.t().tolist()))
    
    neg_edges = []
    while len(neg_edges) < num_neg_samples:
        src = random.randint(0, num_nodes - 1)
        dst = random.randint(0, num_nodes - 1)
        
        if src != dst and (src, dst) not in existing:
            neg_edges.append([src, dst])
            existing.add((src, dst))
            existing.add((dst, src))
    
    return torch.tensor(neg_edges, dtype=torch.long).t()


def edge_index_to_adj_list(edge_index: Tensor, num_nodes: int) -> Dict[int, List[int]]:
    """
    Convert edge index to adjacency list.
    
    Args:
        edge_index: Edge connectivity
        num_nodes: Number of nodes
        
    Returns:
        Adjacency list dictionary
    """
    adj = {i: [] for i in range(num_nodes)}
    
    for s, d in edge_index.t().tolist():
        adj[s].append(d)
        adj[d].append(s)
    
    return adj


def compute_normalized_laplacian(edge_index: Tensor, num_nodes: int) -> Tensor:
    """
    Compute normalized graph Laplacian.
    
    Args:
        edge_index: Edge connectivity
        num_nodes: Number of nodes
        
    Returns:
        Normalized Laplacian as dense tensor
    """
    # Compute adjacency matrix
    adj = torch.zeros(num_nodes, num_nodes)
    for s, d in edge_index.t().tolist():
        adj[s, d] = 1
        adj[d, s] = 1
    
    # Compute degree matrix
    degree = adj.sum(dim=-1)
    d_inv_sqrt = degree.pow(-0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
    
    # Normalized Laplacian: I - D^-1/2 A D^-1/2
    laplacian = torch.eye(num_nodes) - d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt
    
    return laplacian


def gcn_normalize(edge_index: Tensor, num_nodes: int, dtype: torch.dtype = torch.float32) -> Tuple[Tensor, Tensor]:
    """
    Compute GCN-style normalization for edge_index.
    
    Args:
        edge_index: Edge connectivity
        num_nodes: Number of nodes
        dtype: Output dtype
        
    Returns:
        Tuple of (edge_index, norm)
    """
    src, dst = edge_index
    
    # Degree
    degree = torch.zeros(num_nodes, dtype=dtype)
    degree.scatter_add_(0, src, torch.ones_like(src, dtype=dtype))
    degree.scatter_add_(0, dst, torch.ones_like(dst, dtype=dtype))
    
    # Symmetric normalization
    degree_inv_sqrt = degree.pow(-0.5)
    degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0
    
    norm = degree_inv_sqrt[src] * degree_inv_sqrt[dst]
    
    return edge_index, norm


def accuracy(preds: Tensor, labels: Tensor) -> float:
    """
    Compute classification accuracy.
    
    Args:
        preds: Predicted labels
        labels: True labels
        
    Returns:
        Accuracy
    """
    return (preds == labels).float().mean().item()


def f1_score(preds: Tensor, labels: Tensor, num_classes: int = 2, average: str = 'macro') -> float:
    """
    Compute F1 score.
    
    Args:
        preds: Predicted labels
        labels: True labels
        num_classes: Number of classes
        average: Averaging method ('macro', 'micro', 'weighted')
        
    Returns:
        F1 score
    """
    preds = preds.cpu().numpy()
    labels = labels.cpu().numpy()
    
    from sklearn.metrics import f1_score as sk_f1
    
    return sk_f1(labels, preds, average=average, zero_division=0)


def auroc(preds: Tensor, labels: Tensor) -> float:
    """
    Compute area under ROC curve.
    
    Args:
        preds: Prediction probabilities
        labels: True labels
        
    Returns:
        AUROC score
    """
    from sklearn.metrics import roc_auc_score
    
    return roc_auc_score(labels.cpu().numpy(), preds.cpu().numpy())


def collate_fn(graphs: List) -> Dict:
    """
    Collate function for DataLoader.
    
    Args:
        graphs: List of Graph objects
        
    Returns:
        Batched data dictionary
    """
    return GraphDataLoader._collate_graphs(graphs)


class GraphDataLoader:
    """Dummy class for type hints - imported from data.loaders."""
    @staticmethod
    def _collate_graphs(graphs):
        from nexusgraph.data.loaders import GraphDataLoader
        return GraphDataLoader._collate_graphs(graphs)


class Log:
    """Simple logger."""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
    
    def __call__(self, msg: str):
        if self.verbose:
            print(msg)


def get_device() -> torch.device:
    """Get best available device."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def to_device(data: Tensor, device: torch.device) -> Tensor:
    """Move tensor to device."""
    return data.to(device)
