"""
Model: 2x GATv2 per frame + bidirectional GRU over time, scene-level
attention pooling, and MLP trajectory head for multi-step displacement
regression.
"""

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv


class PlayerSpatiotemporalGNN(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        edge_feature_dim: int,
        cnn_raw_dim: int = 512,
        cnn_proj_dim: int = 128,
        gat_hidden_dim: int = 64,
        gat_heads: int = 4,
        gru_hidden_dim: int = 128,
        dropout: float = 0.1,
        max_seq_len: int = 30,
        horizon: int = 12,
    ):
        super().__init__()

        self.cnn_raw_dim = cnn_raw_dim
        self.horizon = horizon
        scalar_dim = node_feature_dim - cnn_raw_dim

        if cnn_raw_dim > 0:
            self.cnn_proj = nn.Sequential(
                nn.Linear(cnn_raw_dim, 256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, cnn_proj_dim),
            )
            actual_node_dim = cnn_proj_dim + scalar_dim
        else:
            self.cnn_proj = None
            actual_node_dim = scalar_dim

        # Learned edge representations (NRI-style) with residual.
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_feature_dim, edge_feature_dim * 4),
            nn.ReLU(),
            nn.Linear(edge_feature_dim * 4, edge_feature_dim),
        )

        # Input projection for residual connection.
        self.input_proj = nn.Linear(actual_node_dim, gat_hidden_dim)

        self.gat1 = GATv2Conv(
            in_channels=actual_node_dim,
            out_channels=gat_hidden_dim,
            heads=gat_heads,
            concat=False,
            edge_dim=edge_feature_dim,
            dropout=dropout,
            add_self_loops=False,
        )
        self.ln1 = nn.LayerNorm(gat_hidden_dim)

        self.ffn1 = nn.Sequential(
            nn.Linear(gat_hidden_dim, gat_hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gat_hidden_dim * 4, gat_hidden_dim),
            nn.Dropout(dropout),
        )
        self.ln1_ffn = nn.LayerNorm(gat_hidden_dim)

        self.gat2 = GATv2Conv(
            in_channels=gat_hidden_dim,
            out_channels=gat_hidden_dim,
            heads=gat_heads,
            concat=False,
            edge_dim=edge_feature_dim,
            dropout=dropout,
            add_self_loops=False,
        )
        self.ln2 = nn.LayerNorm(gat_hidden_dim)

        self.ffn2 = nn.Sequential(
            nn.Linear(gat_hidden_dim, gat_hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gat_hidden_dim * 4, gat_hidden_dim),
            nn.Dropout(dropout),
        )
        self.ln2_ffn = nn.LayerNorm(gat_hidden_dim)

        self.frame_dim = gat_hidden_dim
        self.dropout = nn.Dropout(dropout)

        # Learnable temporal position encoding added before GRU.
        self.temporal_pe = nn.Embedding(max_seq_len, gat_hidden_dim)

        # Bidirectional GRU: full observation window is available before
        # prediction, so both directions provide useful context.
        self.gru = nn.GRU(
            input_size=self.frame_dim,
            hidden_size=gru_hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        # Project concatenated fwd+bwd back to gru_hidden_dim.
        self.gru_proj = nn.Linear(gru_hidden_dim * 2, gru_hidden_dim)

        # Scene-level attention pooling.
        self.scene_attn = nn.Linear(gru_hidden_dim, 1)
        head_input_dim = gru_hidden_dim + gru_hidden_dim  # player + scene

        # Multi-step trajectory head: predicts (dx, dy) at each of H future steps.
        self.traj_head = nn.Sequential(
            nn.Linear(head_input_dim, gru_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden_dim, horizon * 2),
        )

    def encode_frame(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        if self.cnn_proj is not None and self.cnn_raw_dim > 0:
            cnn_raw = x[:, :self.cnn_raw_dim]
            scalars = x[:, self.cnn_raw_dim:]
            cnn_proj = self.cnn_proj(cnn_raw)
            x = torch.cat([cnn_proj, scalars], dim=-1)

        # Learn edge representations with residual.
        edge_attr = edge_attr + self.edge_mlp(edge_attr)

        # GAT1 + residual + LayerNorm + FFN.
        residual = self.input_proj(x)
        h = self.gat1(x, edge_index, edge_attr)
        h = self.ln1(h + residual)
        h = F.elu(h)
        h = self.dropout(h)
        h = self.ln1_ffn(h + self.ffn1(h))

        # GAT2 + residual + LayerNorm + FFN.
        h2 = self.gat2(h, edge_index, edge_attr)
        h = self.ln2(h2 + h)
        h = F.elu(h)
        h = self.ln2_ffn(h + self.ffn2(h))
        return h

    def _scene_context(
        self, h: torch.Tensor, mask: torch.Tensor,
    ) -> torch.Tensor:
        """Attention-weighted scene pooling per time step.

        Args:
            h: [T, N, H] player embeddings after GRU.
            mask: [T, N] boolean mask of valid players.

        Returns:
            scene: [T, N, H] scene context vector broadcast to each player.
        """
        # Compute attention scores, masking out invalid players.
        scores = self.scene_attn(h).squeeze(-1)  # [T, N]
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)  # [T, N]
        weights = weights.masked_fill(~mask, 0.0)

        # Weighted sum across players → [T, H]
        scene_vec = torch.einsum("tn,tnh->th", weights, h)

        # Broadcast back to each player → [T, N, H]
        return scene_vec.unsqueeze(1).expand_as(h)

    def forward(self, frames_data: List[dict]) -> torch.Tensor:
        """Returns predicted trajectory residuals: [1, N, H, 2].

        Predictions are produced only from the LAST frame to prevent the
        backward GRU from leaking future observation positions into
        intermediate-frame predictions (encoder-decoder pattern used by
        Trajectron++, STGAT, etc.).
        """
        # Build per-frame node embeddings: [T, N, F]
        frame_embs = []
        masks = []
        for frame in frames_data:
            z = self.encode_frame(frame["x"], frame["edge_index"], frame["edge_attr"])
            frame_embs.append(z)
            masks.append(frame["mask"])

        z_seq = torch.stack(frame_embs, dim=0)  # [T, N, F]
        mask_seq = torch.stack(masks, dim=0)  # [T, N] bool

        # Add learnable temporal position encoding.
        T = z_seq.size(0)
        t_ids = torch.arange(T, device=z_seq.device)
        t_ids = t_ids.clamp(max=self.temporal_pe.num_embeddings - 1)
        z_seq = z_seq + self.temporal_pe(t_ids).unsqueeze(1)  # [T, 1, F] broadcast

        # Zero-out padded nodes BEFORE the GRU so it doesn't process noise.
        z_seq = z_seq * mask_seq.unsqueeze(-1).float()

        # GRU expects [batch, seq, feat], batch is node dimension here.
        z_seq = z_seq.transpose(0, 1)  # [N, T, F]
        h_seq, _ = self.gru(z_seq)  # [N, T, 2*H] (bidirectional)
        h_seq = self.gru_proj(h_seq)  # [N, T, H]
        h_seq = h_seq.transpose(0, 1)  # [T, N, H]

        # Zero-out padded nodes again after GRU.
        h_seq = h_seq * mask_seq.unsqueeze(-1).float()

        # --- Only use LAST frame for prediction (encoder-decoder pattern) ---
        h_last = h_seq[T - 1:T]          # [1, N, H]
        mask_last = mask_seq[T - 1:T]    # [1, N]

        # Scene-level attention from the last frame only.
        scene = self._scene_context(h_last, mask_last)
        h_aug = torch.cat([h_last, scene], dim=-1)  # [1, N, 2H]

        # Multi-step trajectory prediction: [1, N, H*2] → [1, N, H, 2]
        traj_flat = self.traj_head(h_aug)  # [1, N, H*2]
        N = traj_flat.size(1)
        traj = traj_flat.view(1, N, self.horizon, 2)
        return traj


class TemporalGNNSequenceModel(nn.Module):
    """Thin wrapper preserved for compatibility with training code."""

    def __init__(self, base_model: PlayerSpatiotemporalGNN):
        super().__init__()
        self.model = base_model

    def forward(self, frames_data: List[dict]) -> torch.Tensor:
        return self.model(frames_data)
