"""
Sparse Matrix Operations for NexusGraph
========================================
Efficient sparse matrix operations for large-scale graph processing.
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import torch
from typing import Tuple, Optional, List, Union
from torch import Tensor


class SparseMatrixOps:
    """Collection of sparse matrix operations for graph computations."""
    
    @staticmethod
    def normalize_adjacency(adj: sp.spmatrix, method: str = 'symmetric') -> sp.spmatrix:
        """
        Normalize adjacency matrix.
        
        Args:
            adj: Sparse adjacency matrix
            method: 'symmetric' (D^-1/2 A D^-1/2) or 'row' (D^-1 A)
            
        Returns:
            Normalized sparse adjacency matrix
        """
        degrees = np.array(adj.sum(axis=1)).flatten()
        degrees[degrees == 0] = 1  # Avoid division by zero
        
        if method == 'symmetric':
            d_inv_sqrt = np.power(degrees, -0.5)
            d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
            return d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt
        elif method == 'row':
            d_inv = 1.0 / degrees
            d_mat_inv = sp.diags(d_inv)
            return d_mat_inv @ adj
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    @staticmethod
    def add_self_loops(adj: sp.spmatrix, fill_value: float = 1.0) -> sp.spmatrix:
        """Add self-loops to adjacency matrix."""
        n = adj.shape[0]
        identity = sp.eye(n) * fill_value
        return adj + identity
    
    @staticmethod
    def sparse_mm(A: sp.spmatrix, B: Union[sp.spmatrix, np.ndarray]) -> sp.spmatrix:
        """
        Multiply two sparse matrices efficiently.
        
        Args:
            A: First sparse matrix
            B: Second sparse matrix or dense array
            
        Returns:
            Result of A @ B
        """
        if isinstance(B, np.ndarray):
            B = sp.csr_matrix(B)
        return A @ B
    
    @staticmethod
    def to_torch_sparse(adj: sp.spmatrix, device: Optional[torch.device] = None) -> torch.sparse.Tensor:
        """
        Convert scipy sparse matrix to PyTorch sparse tensor.
        
        Args:
            adj: Scipy sparse matrix
            device: Target device
            
        Returns:
            PyTorch sparse tensor
        """
        adj_coo = adj.tocoo()
        indices = torch.from_numpy(np.vstack([adj_coo.row, adj_coo.col])).long()
        values = torch.from_numpy(adj_coo.data).float()
        size = adj.shape
        
        sparse_tensor = torch.sparse_coo_tensor(indices, values, size)
        
        if device is not None:
            sparse_tensor = sparse_tensor.to(device)
        
        return sparse_tensor.coalesce()
    
    @staticmethod
    def from_torch_sparse(sparse_tensor: torch.sparse.Tensor) -> sp.spmatrix:
        """
        Convert PyTorch sparse tensor to scipy sparse matrix.
        
        Args:
            sparse_tensor: PyTorch sparse tensor
            
        Returns:
            Scipy sparse matrix
        """
        indices = sparse_tensor._indices().numpy()
        values = sparse_tensor._values().numpy()
        size = sparse_tensor.size()
        
        return sp.csr_matrix((values, (indices[0], indices[1])), shape=size)
    
    @staticmethod
    def graph_convolution(adj: sp.spmatrix, features: np.ndarray, 
                         weights: np.ndarray) -> np.ndarray:
        """
        Perform graph convolution: A @ X @ W
        
        Args:
            adj: Sparse adjacency matrix
            features: Node feature matrix (N x D)
            weights: Weight matrix (D x F)
            
        Returns:
            Convolved features (N x F)
        """
        return adj @ features @ weights
    
    @staticmethod
    def top_k_sparse(adj: sp.spmatrix, k: int, axis: int = 1) -> sp.spmatrix:
        """
        Keep top-k neighbors for each node.
        
        Args:
            adj: Sparse adjacency matrix
            k: Number of neighbors to keep
            axis: Axis to operate on (1 for row-wise, 0 for column-wise)
            
        Returns:
            Sparse matrix with top-k connections
        """
        if axis == 1:
            def filter_fn(row_data, row_indices):
                if len(row_indices) <= k:
                    return row_data, row_indices
                top_k_idx = np.argsort(row_data)[-k:]
                return row_data[top_k_idx], row_indices[top_k_idx]
        else:
            def filter_fn(col_data, col_indices):
                if len(col_indices) <= k:
                    return col_data, col_indices
                top_k_idx = np.argsort(col_data)[-k:]
                return col_data[top_k_idx], col_indices[top_k_idx]
        
        if sp.isspmatrix_csr(adj):
            adj_list = []
            for i in range(adj.shape[0]):
                start, end = adj.indptr[i], adj.indptr[i + 1]
                data = adj.data[start:end]
                indices = adj.indices[start:end]
                new_data, new_indices = filter_fn(data, indices)
                adj_list.append((new_indices, new_data, len(new_data)))
            
            rows = []
            cols = []
            values = []
            for i, (indices, data, nnz) in enumerate(adj_list):
                rows.extend([i] * nnz)
                cols.extend(indices)
                values.extend(data)
            
            return sp.csr_matrix((values, (rows, cols)), shape=adj.shape)
        
        return adj.tocsr()
    
    @staticmethod
    def approximate_sparse(A: sp.spmatrix, B: sp.spmatrix, 
                          method: str = 'srr', k: int = 50) -> sp.spmatrix:
        """
        Approximate sparse matrix operations for efficiency.
        
        Args:
            A: First sparse matrix
            B: Second sparse matrix
            method: Approximation method ('srr' for sparse row removal, 'sample')
            k: Approximation parameter
            
        Returns:
            Approximated result
        """
        if method == 'srr':
            # Sparse Row Removal - keep top-k rows of B
            row_sums = np.array(B.sum(axis=1)).flatten()
            top_k_rows = np.argsort(row_sums)[-k:]
            mask = np.zeros(B.shape[0], dtype=bool)
            mask[top_k_rows] = True
            B_approx = B[mask]
            return A @ B_approx
        elif method == 'sample':
            # Random sampling based approximation
            n = B.shape[0]
            sample_size = min(k, n)
            sample_idx = np.random.choice(n, sample_size, replace=False)
            B_sample = B[sample_idx]
            result = A @ B_sample.T
            return result.T @ (n / sample_size)
        return A @ B


class BatchedSparseOperations:
    """Batched sparse operations for mini-batch processing."""
    
    @staticmethod
    def batched_sparse_mm(matrices: List[sp.spmatrix], 
                         vectors: List[np.ndarray]) -> List[np.ndarray]:
        """
        Perform batched sparse matrix-vector multiplication.
        
        Args:
            matrices: List of sparse matrices
            vectors: List of dense vectors
            
        Returns:
            List of results
        """
        results = []
        for mat, vec in zip(matrices, vectors):
            results.append(mat @ vec)
        return results
    
    @staticmethod
    def stack_sparse_diag(matrices: List[sp.spmatrix]) -> sp.spmatrix:
        """
        Stack sparse matrices diagonally (block diagonal).
        
        Args:
            matrices: List of sparse matrices
            
        Returns:
            Block diagonal sparse matrix
        """
        if not matrices:
            return sp.csr_matrix((0, 0))
        
        total_rows = sum(m.shape[0] for m in matrices)
        total_cols = sum(m.shape[1] for m in matrices)
        
        rows = []
        cols = []
        data = []
        row_offset = 0
        col_offset = 0
        
        for mat in matrices:
            r, c = mat.shape
            mat_coo = mat.tocoo()
            rows.extend(mat_coo.row + row_offset)
            cols.extend(mat_coo.col + col_offset)
            data.extend(mat_coo.data)
            row_offset += r
            col_offset += c
        
        return sp.csr_matrix((data, (rows, cols)), shape=(total_rows, total_cols))
    
    @staticmethod
    def batched_normalize(matrices: List[sp.spmatrix], 
                         method: str = 'symmetric') -> List[sp.spmatrix]:
        """
        Normalize a batch of sparse matrices.
        
        Args:
            matrices: List of sparse matrices
            method: Normalization method
            
        Returns:
            List of normalized matrices
        """
        return [SparseMatrixOps.normalize_adjacency(m, method) for m in matrices]


def degree_normalize(features: Tensor, edge_index: Tensor, 
                     num_nodes: Optional[int] = None) -> Tensor:
    """
    Degree-normalize node features based on graph structure.
    
    Args:
        features: Node feature matrix
        edge_index: Edge connectivity
        num_nodes: Number of nodes
        
    Returns:
        Degree-normalized features
    """
    if num_nodes is None:
        num_nodes = features.shape[0]
    
    src, dst = edge_index[0], edge_index[1]
    
    # Compute degrees
    degrees = torch.zeros(num_nodes, device=features.device)
    degrees.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float))
    degrees.scatter_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
    
    # Normalize
    degrees_inv = 1.0 / (degrees + 1e-8)
    degrees_inv[torch.isinf(degrees_inv)] = 0
    
    return features * degrees_inv.unsqueeze(-1)


def graph_gathering(edge_index: Tensor, node_features: Tensor, 
                   num_nodes: Optional[int] = None) -> Tuple[Tensor, Tensor]:
    """
    Gather features from source nodes for each edge.
    
    Args:
        edge_index: Edge connectivity (2 x num_edges)
        node_features: Node feature matrix (num_nodes x feature_dim)
        num_nodes: Number of nodes
        
    Returns:
        Tuple of (source_features, edge_weights)
    """
    src, dst = edge_index
    
    # Gather source node features
    src_features = node_features[src]
    
    # Compute edge weights based on source node degrees
    if num_nodes is None:
        num_nodes = node_features.shape[0]
    
    degrees = torch.zeros(num_nodes, device=node_features.device)
    degrees.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float))
    
    # Normalize by sqrt of degrees
    edge_weights = 1.0 / torch.sqrt(degrees[src] + 1e-8)
    
    return src_features, edge_weights


def edge_softmax(edge_index: Tensor, scores: Tensor, 
                 num_nodes: Optional[int] = None) -> Tensor:
    """
    Compute softmax over edges for each node (used in attention).
    
    Args:
        edge_index: Edge connectivity
        scores: Attention scores for each edge
        num_nodes: Number of nodes
        
    Returns:
        Softmax-normalized scores
    """
    src, dst = edge_index
    
    if num_nodes is None:
        num_nodes = max(src.max().item(), dst.max().item()) + 1
    
    # Compute softmax per destination node
    max_scores = torch.zeros(num_nodes, device=scores.device)
    max_scores = max_scores.scatter_reduce(
        0, dst.unsqueeze(-1), scores.unsqueeze(-1), reduce='amax', include_self=True
    ).squeeze(-1)
    
    # Subtract max for numerical stability
    stable_scores = scores - max_scores[src]
    
    # Sum exponentials per destination
    exp_scores = torch.exp(stable_scores)
    sum_exp = torch.zeros(num_nodes, device=scores.device)
    sum_exp = sum_exp.scatter_add(0, dst, exp_scores)
    
    # Normalize
    return exp_scores / (sum_exp[src] + 1e-8)
