"""
Training and evaluation utilities for SportsMOT GNN trajectory prediction.

Multi-step regression: predicts (dx, dy) at each future step t+1..t+H.
No classification head — mover status derived from predicted displacement.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data import MOTDataset, build_knn_graph, compute_edge_features, to_torch_geometric
from .model import TemporalGNNSequenceModel


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------

def _normalize_scalars(
    cx: float,
    cy: float,
    vx: float,
    vy: float,
    ax: float,
    ay: float,
    w: float,
    h: float,
    vis: float,
    seq: MOTDataset,
) -> np.ndarray:
    iw = float(max(1, seq.seqinfo.get("imWidth", 1920)))
    ih = float(max(1, seq.seqinfo.get("imHeight", 1080)))

    if seq.homography is not None:
        pos_scale = 15.0
        vel_scale = 1.0
    else:
        pos_scale = max(iw, ih)
        vel_scale = pos_scale / float(max(1, seq.seqinfo.get("frameRate", 25)))

    speed = np.hypot(vx, vy)

    return np.array(
        [
            cx / pos_scale,
            cy / pos_scale,
            vx / vel_scale,
            vy / vel_scale,
            speed / vel_scale,
            ax / vel_scale,
            ay / vel_scale,
            w / iw,
            h / ih,
            float(np.clip(vis, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Batch construction — multi-step trajectory labels
# ---------------------------------------------------------------------------

def build_temporal_batch(
    seq: MOTDataset,
    frame_ids: List[int],
    horizon: int = 12,
    k_neighbors: int = 6,
    augment: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[dict], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      frames_data  : list of graph dicts per time step
      targets_traj : [T, N, H, 2] true displacement at each future step
      baseline_traj: [T, N, H, 2] constant-velocity baseline at each step
      target_mask  : [T, N, H] bool — valid where player exists at both t and t+h
      frame_mask   : [T, N] bool — visible at current frame
    """
    all_visible = set()
    for fid in frame_ids:
        all_visible.update(seq.get_visible_tracks(fid))
    track_ids = sorted(all_visible)
    N = len(track_ids)
    T = len(frame_ids)
    H = horizon

    if N == 0:
        return (
            [],
            np.zeros((0, 0, H, 2), np.float32),
            np.zeros((0, 0, H, 2), np.float32),
            np.zeros((0, 0, H), bool),
            np.zeros((0, 0), bool),
        )

    # Pre-compute augmentation transform (consistent across all frames).
    if augment and rng is not None:
        angle = rng.uniform(-np.pi / 6, np.pi / 6)
        c, s = np.cos(angle), np.sin(angle)
        aug_R = np.array([[c, -s], [s, c]], dtype=np.float32)
        aug_flip = rng.random() < 0.5
        aug_scale = rng.uniform(0.9, 1.1)
    else:
        aug_R = None
        aug_flip = False
        aug_scale = 1.0

    node_dim = seq.cnn_feature_dim + 10
    frames_data: List[dict] = []
    y_traj_all = np.zeros((T, N, H, 2), dtype=np.float32)
    b_traj_all = np.zeros((T, N, H, 2), dtype=np.float32)
    tgt_mask_all = np.zeros((T, N, H), dtype=bool)
    frame_mask_all = np.zeros((T, N), dtype=bool)
    prev_pos: Optional[np.ndarray] = None  # positions from previous frame
    prev_visible: Optional[set] = None  # track IDs visible in previous frame

    for t_idx, frame_id in enumerate(frame_ids):
        visible = set(seq.get_visible_tracks(frame_id))

        node_feats = []
        positions = []
        velocities = []
        accelerations = []
        vis_values = []

        for i, tid in enumerate(track_ids):
            if tid not in visible:
                node_feats.append(np.zeros((node_dim,), dtype=np.float32))
                positions.append([0.0, 0.0])
                velocities.append([0.0, 0.0])
                accelerations.append([0.0, 0.0])
                vis_values.append(0.0)
                continue

            frame_mask_all[t_idx, i] = True
            box = seq.tracks[tid][frame_id]
            x, y, w, h = box["x"], box["y"], box["w"], box["h"]
            vis = box["visibility"]

            cx, cy = seq.project_point(x + 0.5 * w, y + 0.5 * h)

            # Multi-frame smoothed velocity.
            vx, vy = 0.0, 0.0
            vel_count = 0
            for dt in range(1, 4):
                past_fid = frame_id - dt
                if past_fid in seq.tracks[tid]:
                    past = seq.tracks[tid][past_fid]
                    past_cx, past_cy = seq.project_point(
                        past["x"] + 0.5 * past["w"],
                        past["y"] + 0.5 * past["h"],
                    )
                    vx += (cx - past_cx) / dt
                    vy += (cy - past_cy) / dt
                    vel_count += 1
            if vel_count > 0:
                vx /= vel_count
                vy /= vel_count

            # Acceleration.
            ax, ay = 0.0, 0.0
            p1f, p2f = frame_id - 1, frame_id - 2
            if p1f in seq.tracks[tid]:
                p1 = seq.tracks[tid][p1f]
                c1 = seq.project_point(p1["x"] + 0.5 * p1["w"], p1["y"] + 0.5 * p1["h"])
                ax = (cx - c1[0]) - vx
                ay = (cy - c1[1]) - vy
                if p2f in seq.tracks[tid]:
                    p2 = seq.tracks[tid][p2f]
                    c2 = seq.project_point(p2["x"] + 0.5 * p2["w"], p2["y"] + 0.5 * p2["h"])
                    ax = (cx - 2 * c1[0] + c2[0])
                    ay = (cy - 2 * c1[1] + c2[1])

            cnn = seq.get_cnn_embedding(frame_id, tid)
            if cnn is None:
                cnn = np.zeros((seq.cnn_feature_dim,), dtype=np.float32)
            else:
                nrm = np.linalg.norm(cnn)
                if nrm > 1e-6:
                    cnn = (cnn / nrm).astype(np.float32)

            scalars = _normalize_scalars(cx, cy, vx, vy, ax, ay, w, h, vis, seq)
            feat = np.concatenate([cnn.astype(np.float32), scalars], axis=0)

            node_feats.append(feat)
            positions.append([cx, cy])
            velocities.append([vx, vy])
            accelerations.append([ax, ay])
            vis_values.append(float(np.clip(vis, 0.0, 1.0)))

            # Multi-step labels: displacement at each future step 1..H.
            for step in range(1, H + 1):
                fh = frame_id + step
                if fh in seq.tracks[tid]:
                    bh = seq.tracks[tid][fh]
                    ch = seq.project_point(bh["x"] + 0.5 * bh["w"], bh["y"] + 0.5 * bh["h"])
                    y_traj_all[t_idx, i, step - 1] = [ch[0] - cx, ch[1] - cy]
                    b_traj_all[t_idx, i, step - 1] = [vx * step, vy * step]
                    tgt_mask_all[t_idx, i, step - 1] = True

        node_feats_np = np.asarray(node_feats, dtype=np.float32)
        pos_np = np.asarray(positions, dtype=np.float32)
        vel_np = np.asarray(velocities, dtype=np.float32)
        accel_np = np.asarray(accelerations, dtype=np.float32)
        vis_np = np.asarray(vis_values, dtype=np.float32)
        fm = frame_mask_all[t_idx]

        # Apply trajectory augmentation.
        if aug_R is not None:
            pos_np = pos_np @ aug_R.T
            vel_np = vel_np @ aug_R.T
            accel_np = accel_np @ aug_R.T
            y_traj_all[t_idx] = np.einsum("ij,nhj->nhi", aug_R, y_traj_all[t_idx])
            b_traj_all[t_idx] = np.einsum("ij,nhj->nhi", aug_R, b_traj_all[t_idx])
            if aug_flip:
                pos_np[:, 0] *= -1
                vel_np[:, 0] *= -1
                accel_np[:, 0] *= -1
                y_traj_all[t_idx, :, :, 0] *= -1
                b_traj_all[t_idx, :, :, 0] *= -1
            pos_np *= aug_scale
            vel_np *= aug_scale
            accel_np *= aug_scale
            y_traj_all[t_idx] *= aug_scale
            b_traj_all[t_idx] *= aug_scale

            # Sync node scalar features with augmented coordinates.
            # Scalars layout: [cx, cy, vx, vy, speed, ax, ay, w, h, vis]
            cnn_d = seq.cnn_feature_dim
            # Positions (already divided by pos_scale; rotation preserves scale).
            node_feats_np[:, cnn_d:cnn_d + 2] = (
                node_feats_np[:, cnn_d:cnn_d + 2] @ aug_R.T
            )
            # Velocities
            node_feats_np[:, cnn_d + 2:cnn_d + 4] = (
                node_feats_np[:, cnn_d + 2:cnn_d + 4] @ aug_R.T
            )
            # Accelerations
            node_feats_np[:, cnn_d + 5:cnn_d + 7] = (
                node_feats_np[:, cnn_d + 5:cnn_d + 7] @ aug_R.T
            )
            if aug_flip:
                node_feats_np[:, cnn_d + 0] *= -1  # cx
                node_feats_np[:, cnn_d + 2] *= -1  # vx
                node_feats_np[:, cnn_d + 5] *= -1  # ax
            # Scale jitter
            node_feats_np[:, cnn_d:cnn_d + 2] *= aug_scale       # pos
            node_feats_np[:, cnn_d + 2:cnn_d + 4] *= aug_scale   # vel
            node_feats_np[:, cnn_d + 5:cnn_d + 7] *= aug_scale   # accel
            # Recompute speed from augmented velocity
            node_feats_np[:, cnn_d + 4] = np.linalg.norm(
                node_feats_np[:, cnn_d + 2:cnn_d + 4], axis=1
            )

        valid_ids = np.where(fm)[0]
        ei_local, _ = build_knn_graph(pos_np[fm], k=k_neighbors)
        if ei_local.shape[1] > 0:
            edge_index = np.vstack([valid_ids[ei_local[0]], valid_ids[ei_local[1]]]).astype(np.int64)
        else:
            edge_index = np.zeros((2, 0), dtype=np.int64)

        cnn_embs = node_feats_np[:, :seq.cnn_feature_dim] if seq.cnn_feature_dim > 0 else None
        edge_attr = compute_edge_features(
            pos_np, vel_np, edge_index, cnn_embs,
            accelerations=accel_np, visibilities=vis_np,
            prev_positions=prev_pos,
        )

        # Normalize edge features.
        if edge_attr.shape[0] > 0:
            if seq.homography is not None:
                edge_scale = 15.0
            else:
                edge_scale = float(max(
                    seq.seqinfo.get("imWidth", 1920),
                    seq.seqinfo.get("imHeight", 1080),
                ))
            edge_attr[:, 0] /= edge_scale   # dist
            edge_attr[:, 1] /= edge_scale   # dx
            edge_attr[:, 2] /= edge_scale   # dy
            edge_attr[:, 3] /= edge_scale   # rel_speed
            edge_attr[:, 5] /= edge_scale   # alignment
            edge_attr[:, 6] /= edge_scale   # accel_diff
            edge_attr[:, 9] /= edge_scale   # delta_dist

        # Save positions for next frame's temporal delta features.
        # Only carry forward positions for currently-visible players;
        # zero out invisible ones so delta features aren't computed
        # against stale [0,0] positions.
        clean_prev = pos_np.copy()
        if prev_visible is not None:
            for i, tid in enumerate(track_ids):
                if tid not in visible and tid not in prev_visible:
                    clean_prev[i] = 0.0
        prev_pos = clean_prev
        prev_visible = visible

        x_t, ei_t, ea_t, m_t = to_torch_geometric(node_feats_np, edge_index, edge_attr, fm)

        frames_data.append(
            {
                "x": x_t,
                "edge_index": ei_t,
                "edge_attr": ea_t,
                "mask": m_t,
                "track_ids": track_ids,
                "positions": torch.from_numpy(pos_np.astype(np.float32)),
            }
        )

    return (
        frames_data,
        y_traj_all,
        b_traj_all,
        tgt_mask_all,
        frame_mask_all,
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_step(
    model: TemporalGNNSequenceModel,
    frames_data: List[dict],
    targets_traj: np.ndarray,
    baseline_traj: np.ndarray,
    target_mask: np.ndarray,
    optimizer: torch.optim.Optimizer,
    grad_clip_norm: float = 1.0,
    device: str = "cpu",
) -> float:
    """Pure trajectory regression loss (Smooth L1, horizon-weighted).

    Model outputs [1, N, H, 2] (last-frame-only prediction).
    Loss is computed against the last frame's targets only.
    """
    model.train()
    optimizer.zero_grad()

    # Model predicts residuals: [1, N, H, 2] (last frame only)
    pred_residual = model(frames_data)

    # Extract last-frame targets/baseline/mask: [N, H, ...]
    T = targets_traj.shape[0]
    lf = T - 1
    y_lf = torch.tensor(targets_traj[lf:lf+1], dtype=torch.float32, device=device)
    b_lf = torch.tensor(baseline_traj[lf:lf+1], dtype=torch.float32, device=device)
    mask_lf = torch.tensor(target_mask[lf:lf+1], dtype=torch.bool, device=device)

    if mask_lf.sum().item() == 0:
        return 0.0

    # Predicted trajectory = CV baseline + learned residual.
    pred_traj = b_lf + pred_residual

    # Smooth L1 on valid (1, N, H) entries.
    err = F.smooth_l1_loss(pred_traj, y_lf, reduction="none")  # [1,N,H,2]
    err = err.mean(dim=-1)  # [1,N,H] — average over dx,dy

    # Weight later horizons more (linearly 1..2) — where CV is weakest.
    H = err.size(2)
    horizon_w = torch.linspace(1.0, 2.0, H, device=device)  # [H]
    err = err * horizon_w.unsqueeze(0).unsqueeze(0)  # [1,N,H]

    loss = err[mask_lf].mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    return float(loss.item())


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def compute_val_loss(
    model: TemporalGNNSequenceModel,
    frames_data: List[dict],
    targets_traj: np.ndarray,
    baseline_traj: np.ndarray,
    target_mask: np.ndarray,
    device: str = "cpu",
) -> float:
    """Compute the same Smooth L1 loss used in training, without backprop."""
    model.eval()
    with torch.no_grad():
        pred_residual = model(frames_data)  # [1, N, H, 2]

    T = targets_traj.shape[0]
    lf = T - 1
    y_lf = torch.tensor(targets_traj[lf:lf+1], dtype=torch.float32, device=device)
    b_lf = torch.tensor(baseline_traj[lf:lf+1], dtype=torch.float32, device=device)
    mask_lf = torch.tensor(target_mask[lf:lf+1], dtype=torch.bool, device=device)

    if mask_lf.sum().item() == 0:
        return 0.0

    pred_traj = b_lf + pred_residual
    err = F.smooth_l1_loss(pred_traj, y_lf, reduction="none").mean(dim=-1)
    H = err.size(2)
    horizon_w = torch.linspace(1.0, 2.0, H, device=device)
    err = err * horizon_w.unsqueeze(0).unsqueeze(0)
    return float(err[mask_lf].mean().item())


def evaluate_window(
    model: TemporalGNNSequenceModel,
    frames_data: List[dict],
    targets_traj: np.ndarray,
    baseline_traj: np.ndarray,
    target_mask: np.ndarray,
    device: str = "cpu",
) -> Dict[str, float]:
    """Evaluate trajectory predictions using only the last observed frame.

    Predictions from the last frame (t = T-1) all point outside the
    observation window, giving honest out-of-sample metrics.  Per-step
    ADE is computed across all frames (same horizon = same difficulty).
    """
    model.eval()
    with torch.no_grad():
        pred_residual = model(frames_data)  # [1, N, H, 2]

    T = target_mask.shape[0]
    lf = T - 1
    H = target_mask.shape[2]

    # Model outputs [1, N, H, 2]; combine with last-frame baseline.
    pred_traj = pred_residual.cpu().numpy() + baseline_traj[lf:lf+1]  # [1, N, H, 2]

    lf_pred = pred_traj[0]                   # [N, H, 2]
    lf_tgt = targets_traj[lf]                # [N, H, 2]
    lf_base = baseline_traj[lf]              # [N, H, 2]
    lf_valid = target_mask[lf].astype(bool)  # [N, H]

    if lf_valid.sum() == 0:
        return {k: 0.0 for k in _metric_keys()}

    lf_err = np.linalg.norm(lf_pred - lf_tgt, axis=-1)   # [N, H]
    lf_cv = np.linalg.norm(lf_base - lf_tgt, axis=-1)    # [N, H]
    lf_res = np.linalg.norm(lf_pred - lf_base, axis=-1)  # [N, H]

    ade = float(lf_err[lf_valid].mean())
    cv_ade = float(lf_cv[lf_valid].mean())
    mean_res = float(lf_res[lf_valid].mean())

    # Per-step ADE from last frame only (consistent with ADE/FDE protocol).
    def _ade_at(step_idx: int) -> float:
        m = lf_valid[:, step_idx]  # [N]
        return float(lf_err[:, step_idx][m].mean()) if m.sum() > 0 else 0.0

    ade_h1 = _ade_at(0)
    ade_h6 = _ade_at(min(5, H - 1))
    ade_hmax = _ade_at(H - 1)

    # FDE = error at the FINAL horizon step from the last frame.
    fde_valid = lf_valid[:, H - 1]  # [N]
    fde_vals = lf_err[:, H - 1][fde_valid].tolist() if fde_valid.sum() > 0 else []
    cv_fde_vals = lf_cv[:, H - 1][fde_valid].tolist() if fde_valid.sum() > 0 else []
    fde = float(np.mean(fde_vals)) if fde_vals else 0.0
    cv_fde = float(np.mean(cv_fde_vals)) if cv_fde_vals else 0.0

    beats_cv = float(np.mean(lf_err[lf_valid] < lf_cv[lf_valid]))
    if fde_vals:
        beats_cv_fde = float(np.mean(np.array(fde_vals) < np.array(cv_fde_vals)))
    else:
        beats_cv_fde = 0.0

    delta_gain = float(np.mean(lf_cv[lf_valid] - lf_err[lf_valid]))

    return {
        "ade": ade,
        "ade_h1": ade_h1,
        "ade_h6": ade_h6,
        "ade_hmax": ade_hmax,
        "fde": fde,
        "cv_ade": cv_ade,
        "cv_fde": cv_fde,
        "beats_cv_rate": beats_cv,
        "beats_cv_rate_fde": beats_cv_fde,
        "delta_gain_over_cv": delta_gain,
        "mean_residual_norm": mean_res,
    }


def _metric_keys() -> List[str]:
    return [
        "ade",
        "ade_h1",
        "ade_h6",
        "ade_hmax",
        "fde",
        "cv_ade",
        "cv_fde",
        "beats_cv_rate",
        "beats_cv_rate_fde",
        "delta_gain_over_cv",
        "mean_residual_norm",
    ]
