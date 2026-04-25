#!/usr/bin/env python3
"""
Main entrypoint for SportsMOT GNN trajectory prediction training.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.optim as optim

from sportsmot.data import MOTDataset
from sportsmot.model import PlayerSpatiotemporalGNN, TemporalGNNSequenceModel
from sportsmot.train import (
    build_temporal_batch,
    compute_val_loss,
    evaluate_window,
    train_step,
)


@dataclass
class Config:
    dataset_root: Path = Path("dataset")
    train_split: str = "train"
    val_split: str = "val"
    train_split_file: Optional[Path] = Path("splits_txt/train.txt")
    val_split_file: Optional[Path] = Path("splits_txt/val.txt")
    max_train_sequences: int = 8
    max_val_sequences: int = 8

    seq_window: int = 20
    horizon: int = 12
    k_neighbors: int = 6

    gat_hidden_dim: int = 64
    gat_heads: int = 4
    gru_hidden_dim: int = 128
    dropout: float = 0.1
    use_cnn: bool = True
    cnn_backbone: str = "dinov2"
    cnn_proj_dim: int = 128

    epochs: int = 30
    lr: float = 5e-4
    weight_decay: float = 1e-4
    train_windows_per_seq: int = 20
    val_windows_per_seq: int = 20
    eval_stride: int = 8

    grad_clip_norm: float = 1.0
    early_stop_patience: int = 7

    run_final_eval: bool = True
    output_dir: Path = Path("results")
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def _read_sequences(split_dir: Path, split_file: Optional[Path], max_n: int) -> List[str]:
    if split_file is not None and split_file.exists():
        with open(split_file, "r", encoding="utf-8") as f:
            seqs = [line.strip() for line in f if line.strip()]
    else:
        if not split_dir.exists():
            return []
        seqs = sorted([d.name for d in split_dir.iterdir() if d.is_dir()])
    return seqs[:max_n]


def _load_datasets(
    root: Path,
    split: str,
    seq_names: List[str],
    use_cnn: bool,
    device: str,
    cnn_backbone: str = "dinov2",
) -> Dict[str, MOTDataset]:
    out: Dict[str, MOTDataset] = {}
    for s in seq_names:
        try:
            ds = MOTDataset(root, s, use_cnn_backbone=use_cnn, cnn_backbone=cnn_backbone, device=device)
            out[s] = ds
            print(f"  [OK] {split}:{s}: {len(ds.tracks)} tracks")
        except Exception as e:
            print(f"  [FAIL] {split}:{s}: {e}")
    return out


def _candidate_starts(ds: MOTDataset, seq_window: int, horizon: int, stride: int = 1) -> List[int]:
    if not ds.tracks:
        return []
    max_frame = max(max(frames.keys()) for frames in ds.tracks.values())
    max_start = max_frame - seq_window - horizon
    if max_start < 1:
        return []
    return list(range(1, max_start + 1, max(1, stride)))


def _sample_train_starts(starts: List[int], n: int, rng: np.random.Generator) -> List[int]:
    if len(starts) <= n:
        return starts
    idx = rng.choice(len(starts), size=n, replace=False)
    return [starts[i] for i in sorted(idx)]


def _spread_starts(starts: List[int], n: int) -> List[int]:
    """Sample up to n starts uniformly spread across the full sequence."""
    if len(starts) <= n:
        return starts
    step = len(starts) / n
    return [starts[int(i * step)] for i in range(n)]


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


def main(cfg: Config) -> None:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("SPORTSMOT GNN TRAINING")
    print("=" * 70)
    print(f"Device: {cfg.device}")
    print(f"Dataset root: {cfg.dataset_root}")

    train_seq_names = _read_sequences(
        cfg.dataset_root / cfg.train_split,
        cfg.train_split_file,
        cfg.max_train_sequences,
    )
    val_seq_names = _read_sequences(
        cfg.dataset_root / cfg.val_split,
        cfg.val_split_file,
        cfg.max_val_sequences,
    )

    print(f"Train sequences: {len(train_seq_names)}")
    print(f"Val sequences: {len(val_seq_names)}")
    if len(train_seq_names) == 0 or len(val_seq_names) == 0:
        print("Need non-empty train and val splits.")
        return

    train_sets = _load_datasets(cfg.dataset_root, cfg.train_split, train_seq_names, cfg.use_cnn, cfg.device, cfg.cnn_backbone)
    val_sets = _load_datasets(cfg.dataset_root, cfg.val_split, val_seq_names, cfg.use_cnn, cfg.device, cfg.cnn_backbone)
    if len(train_sets) == 0 or len(val_sets) == 0:
        print("Could not load train/val datasets.")
        return

    # Pre-extract all CNN embeddings in batched mode for speed.
    if cfg.use_cnn:
        print("\nPre-extracting CNN embeddings...")
        total_extracted = 0
        for split_name, datasets in [("train", train_sets), ("val", val_sets)]:
            for seq_name, ds in datasets.items():
                n = ds.precompute_cnn_embeddings(batch_size=64)
                total_extracted += n
                if n > 0:
                    print(f"  {split_name}:{seq_name}: {n} embeddings", flush=True)
        print(f"  Total: {total_extracted} embeddings cached\n")

    sample_ds = next(iter(train_sets.values()))
    node_feat_dim = sample_ds.cnn_feature_dim + 10

    # Derive edge_feat_dim from an actual graph rather than hardcoding.
    _sample_starts = _candidate_starts(sample_ds, cfg.seq_window, cfg.horizon, stride=1)
    if _sample_starts:
        _s_fids = list(range(_sample_starts[0], _sample_starts[0] + cfg.seq_window))
        _s_batch = build_temporal_batch(sample_ds, _s_fids, horizon=cfg.horizon, k_neighbors=cfg.k_neighbors)
        edge_feat_dim = _s_batch[0][0]["edge_attr"].shape[1] if len(_s_batch[0]) > 0 and _s_batch[0][0]["edge_attr"].shape[0] > 0 else (10 if cfg.use_cnn else 9)
    else:
        edge_feat_dim = 10 if cfg.use_cnn else 9

    model = TemporalGNNSequenceModel(
        PlayerSpatiotemporalGNN(
            node_feature_dim=node_feat_dim,
            edge_feature_dim=edge_feat_dim,
            cnn_raw_dim=sample_ds.cnn_feature_dim,
            cnn_proj_dim=cfg.cnn_proj_dim,
            gat_hidden_dim=cfg.gat_hidden_dim,
            gat_heads=cfg.gat_heads,
            gru_hidden_dim=cfg.gru_hidden_dim,
            dropout=cfg.dropout,
            max_seq_len=cfg.seq_window + 10,
            horizon=cfg.horizon,
        )
    ).to(cfg.device)

    print("\nInitializing model...")
    print(f"  Node features: {node_feat_dim}")
    print(f"  Edge features: {edge_feat_dim}")
    print(f"  CNN features enabled: {cfg.use_cnn} ({cfg.cnn_backbone}, raw={sample_ds.cnn_feature_dim}, proj={cfg.cnn_proj_dim})")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Separate parameters: only apply weight decay to weight matrices, not biases/norms.
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or "bias" in name or "ln" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = optim.Adam(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
    )
    warmup_epochs = min(3, cfg.epochs // 3)
    warmup_sched = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    cosine_sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs - warmup_epochs), eta_min=1e-5)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs])

    print(f"\nTraining for {cfg.epochs} epochs...\n")
    best_score = -1e9
    best_model_path = cfg.output_dir / "best_model.pt"
    patience_counter = 0

    for epoch in range(cfg.epochs):
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        # Collect and shuffle training windows across all sequences.
        train_windows = []
        for seq_name, ds in train_sets.items():
            starts = _candidate_starts(ds, cfg.seq_window, cfg.horizon, stride=1)
            starts = _sample_train_starts(starts, cfg.train_windows_per_seq, rng)
            for st in starts:
                train_windows.append((ds, st))
        rng.shuffle(train_windows)

        n_train_windows = len(train_windows)
        for wi, (ds, st) in enumerate(train_windows):
            if wi % 20 == 0:
                print(f"  [train] window {wi+1}/{n_train_windows}", flush=True)
            frame_ids = list(range(st, st + cfg.seq_window))
            (frames_data, y_traj, b_traj, target_mask, _) = build_temporal_batch(
                ds,
                frame_ids,
                horizon=cfg.horizon,
                k_neighbors=cfg.k_neighbors,
                augment=True,
                rng=rng,
            )
            if len(frames_data) == 0:
                continue

            for fd in frames_data:
                fd["x"] = fd["x"].to(cfg.device)
                fd["edge_index"] = fd["edge_index"].to(cfg.device)
                fd["edge_attr"] = fd["edge_attr"].to(cfg.device)
                fd["mask"] = fd["mask"].to(cfg.device)

            loss = train_step(
                model,
                frames_data,
                y_traj,
                b_traj,
                target_mask,
                optimizer,
                grad_clip_norm=cfg.grad_clip_norm,
                device=cfg.device,
            )
            train_loss_sum += loss
            train_batches += 1

        train_loss = train_loss_sum / max(1, train_batches)

        # Validation.
        val_metric_sum = {k: 0.0 for k in _metric_keys()}
        val_loss_sum = 0.0
        val_batches = 0
        for _, ds in val_sets.items():
            starts = _candidate_starts(ds, cfg.seq_window, cfg.horizon, stride=cfg.eval_stride)
            starts = _spread_starts(starts, cfg.val_windows_per_seq)
            for st in starts:
                frame_ids = list(range(st, st + cfg.seq_window))
                (frames_data, y_traj, b_traj, target_mask, _) = build_temporal_batch(
                    ds,
                    frame_ids,
                    horizon=cfg.horizon,
                    k_neighbors=cfg.k_neighbors,
                )
                if len(frames_data) == 0:
                    continue
                for fd in frames_data:
                    fd["x"] = fd["x"].to(cfg.device)
                    fd["edge_index"] = fd["edge_index"].to(cfg.device)
                    fd["edge_attr"] = fd["edge_attr"].to(cfg.device)
                    fd["mask"] = fd["mask"].to(cfg.device)

                m = evaluate_window(
                    model,
                    frames_data,
                    y_traj,
                    b_traj,
                    target_mask,
                    device=cfg.device,
                )
                vloss = compute_val_loss(
                    model,
                    frames_data,
                    y_traj,
                    b_traj,
                    target_mask,
                    device=cfg.device,
                )
                for k in val_metric_sum:
                    val_metric_sum[k] += m[k]
                val_loss_sum += vloss
                val_batches += 1

        if val_batches > 0:
            for k in val_metric_sum:
                val_metric_sum[k] /= val_batches
            val_loss = val_loss_sum / val_batches
        else:
            val_loss = 0.0

        print(
            f"Epoch {epoch+1:2d}/{cfg.epochs} | "
            f"TrainLoss: {train_loss:.4f} | "
            f"ValLoss: {val_loss:.4f} | "
            f"ADE: {val_metric_sum['ade']:.3f} | "
            f"ADE@h1/h6/hmax: {val_metric_sum['ade_h1']:.3f}/{val_metric_sum['ade_h6']:.3f}/{val_metric_sum['ade_hmax']:.3f} | "
            f"FDE: {val_metric_sum['fde']:.3f} | "
            f"CV ADE: {val_metric_sum['cv_ade']:.3f} | "
            f"BeatCV: {val_metric_sum['beats_cv_rate']:.2f} | "
            f"Gain: {val_metric_sum['delta_gain_over_cv']:.3f}"
        )

        # Best model selection: minimize FDE (most honest single metric).
        score = -val_metric_sum["fde"]
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), best_model_path)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.early_stop_patience:
                print(f"Early stopping at epoch {epoch+1} (no improvement for {cfg.early_stop_patience} epochs)")
                break

        scheduler.step()

    print("\n" + "=" * 70)
    print(f"Training complete. Best model: {best_model_path}")
    print("=" * 70 + "\n")

    if not cfg.run_final_eval:
        print("Final evaluation skipped (run_final_eval=False).")
        return

    model.load_state_dict(torch.load(best_model_path, map_location=cfg.device))
    print("Final evaluation on all validation sequences...")

    out = {k: 0.0 for k in _metric_keys()}
    n_eval = 0
    for _, ds in val_sets.items():
        starts = _candidate_starts(ds, cfg.seq_window, cfg.horizon, stride=cfg.eval_stride)
        starts = _spread_starts(starts, cfg.val_windows_per_seq)
        for st in starts:
            frame_ids = list(range(st, st + cfg.seq_window))
            (frames_data, y_traj, b_traj, target_mask, _) = build_temporal_batch(
                ds,
                frame_ids,
                horizon=cfg.horizon,
                k_neighbors=cfg.k_neighbors,
            )
            if len(frames_data) == 0:
                continue
            for fd in frames_data:
                fd["x"] = fd["x"].to(cfg.device)
                fd["edge_index"] = fd["edge_index"].to(cfg.device)
                fd["edge_attr"] = fd["edge_attr"].to(cfg.device)
                fd["mask"] = fd["mask"].to(cfg.device)

            m = evaluate_window(
                model,
                frames_data,
                y_traj,
                b_traj,
                target_mask,
                device=cfg.device,
            )
            for k in out:
                out[k] += m[k]
            n_eval += 1

    if n_eval > 0:
        for k in out:
            out[k] /= n_eval

        print("\nFinal Metrics (val):")
        print(f"  ADE (all steps):   {out['ade']:.4f}")
        print(f"  ADE @h1:           {out['ade_h1']:.4f}")
        print(f"  ADE @h6:           {out['ade_h6']:.4f}")
        print(f"  ADE @hmax:         {out['ade_hmax']:.4f}")
        print(f"  FDE:               {out['fde']:.4f}")
        print(f"  CV ADE:            {out['cv_ade']:.4f}")
        print(f"  CV FDE:            {out['cv_fde']:.4f}")
        print(f"  Beat CV rate:      {out['beats_cv_rate']:.4f}")
        print(f"  Beat CV FDE rate:  {out['beats_cv_rate_fde']:.4f}")
        print(f"  Delta gain / CV:   {out['delta_gain_over_cv']:.4f}")
        print(f"  Mean residual:     {out['mean_residual_norm']:.4f}")


if __name__ == "__main__":
    cfg = Config(
        dataset_root=Path("dataset"),
        train_split="train",
        val_split="val",
        train_split_file=Path("splits_txt/train.txt") if Path("splits_txt/train.txt").exists() else None,
        val_split_file=Path("splits_txt/val.txt") if Path("splits_txt/val.txt").exists() else None,
        max_train_sequences=8,
        max_val_sequences=6,
        seq_window=20,
        horizon=12,
        k_neighbors=6,
        gat_hidden_dim=64,
        gat_heads=4,
        gru_hidden_dim=128,
        epochs=30,
        lr=5e-4,
        use_cnn=True,
        cnn_backbone="dinov2",
        cnn_proj_dim=128,
        train_windows_per_seq=20,
        val_windows_per_seq=20,
        eval_stride=8,
        grad_clip_norm=1.0,
        run_final_eval=True,
    )
    main(cfg)
