"""
SportsMOT: Clean modular pipeline for player tracking + GNN prediction.
"""

__version__ = "0.1.0"

from .data import MOTDataset, build_knn_graph, compute_edge_features, to_torch_geometric
from .model import PlayerSpatiotemporalGNN, TemporalGNNSequenceModel
from .train import evaluate_window

__all__ = [
    "MOTDataset",
    "build_knn_graph",
    "compute_edge_features",
    "to_torch_geometric",
    "PlayerSpatiotemporalGNN",
    "TemporalGNNSequenceModel",
    "evaluate_window",
]
