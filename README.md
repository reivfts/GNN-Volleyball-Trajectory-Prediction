# SportsMOT GNN Trajectory Prediction

Spatiotemporal graph neural network for multi-step volleyball player trajectory
prediction using SportsMOT tracks and image crops.

Given a sliding window of MOT frames, the model predicts displacement residuals
over a constant-velocity (CV) baseline at each of H future timesteps for every
tracked player.

## Dataset Download

This repository does not include raw SportsMOT data. Download the dataset from:

- SportsMOT project page: https://github.com/MCG-NJU/SportsMOT

After downloading, place sequences under `dataset/` with this layout:

- `dataset/train/<seq_name>/...`
- `dataset/val/<seq_name>/...`
- `dataset/test/<seq_name>/...`
- optional homography files in `dataset/calibration/<seq_name>.npy`

Sequence split files are already included in `splits_txt/`.

## Architecture

### Node Features (per player, per frame)
- **Visual**: DINOv2 ViT-S/14 embedding (384-d) → trainable MLP projection (384→256→128).
  Falls back to ResNet-18 (512-d) if configured with `cnn_backbone="resnet18"`.
- **Kinematic** (10 scalars): position (cx, cy), multi-frame smoothed velocity (vx, vy),
  speed, acceleration (ax, ay), bounding-box size (w, h), visibility
- Positions normalized in world coordinates (meters) via homography when available
- CNN crops include 15% bbox padding for context capture

### Edge Features (per neighbor pair)
- 11 base features: Euclidean distance, relative displacement (dx, dy), relative speed,
  heading angle, motion alignment (dot product of relative position and average velocity),
  acceleration difference, visibility pair min/max, **temporal delta distance** (frame-over-frame
  convergence/divergence), **temporal delta heading** (change in relative bearing)
- +1 optional: CNN cosine similarity (12 total with visual backbone enabled)
- Transformed through a learned NRI-style edge MLP with residual connection
- Normalized to similar magnitude ranges (world-coord scale)

### Graph Construction
- kNN graph (k=6) in projected court coordinates each frame
- Self-loops included for each node
- All annotated players included as nodes (typically 7–10 per sequence)

### Spatial Encoder
- 2× GATv2Conv layers with multi-head attention (4 heads, `add_self_loops=False`)
- Residual connections + LayerNorm + FFN blocks after each layer
- ELU activation + dropout

### Temporal Encoder
- Learned temporal positional embeddings (up to 30 frames)
- 2-layer **bidirectional GRU** over per-player embeddings across the observation window
  (default 20 frames), with a learned projection (256→128) to fuse forward/backward states
- Bidirectional: the full observation window is available before prediction begins, so the
  backward pass provides future-context-within-observation that a causal GRU would miss
- Input pre-masked (padded nodes zeroed before GRU processing)

### Scene-Level Attention Pooling
- Attention-weighted aggregation of all players into a global scene context vector
- Each player's GRU output is concatenated with the scene context before prediction,
  giving every player awareness of the full formation state

### Trajectory Head
- 2-layer MLP → `[T, N, H, 2]` displacement residuals over the CV baseline
- Final prediction: `CV_baseline + learned_residual` at each horizon step
- Default horizon H=12 (0.48s at 25fps)

## Training

### Trajectory Augmentation
- Random rotation (±30°), horizontal flip (50%), scale jitter (0.9–1.1×)
- Applied consistently across all frames in each training window
- Augmentation transforms positions, velocities, accelerations, labels, baselines,
  node scalar features, and edge features in a synchronized manner

### Loss Function
- Smooth L1 loss on `(CV_baseline + predicted_residual)` vs ground-truth displacement
- Linear horizon weighting: step 1 gets weight 1.0, step H gets weight 2.0
- Masked: only valid (non-padded) players with ground-truth at each step contribute

### Optimizer
- Adam with decoupled weight decay (1e-4 for weight matrices, 0.0 for biases/norms)
- Linear warmup (3 epochs, start_factor=0.1) → cosine annealing (eta_min=1e-5)
- Gradient clipping (max norm 1.0)

### Data Pipeline
- Multi-frame smoothed velocity (3-frame average, Trajectron++ style)
- Acceleration via second-order finite difference with 1-frame fallback
- Cross-sequence shuffled training windows (20 windows/seq/epoch by default)

### Overfitting Check
- **Validation loss** (same Smooth L1 + horizon weighting as training) is logged every epoch
  alongside training loss — watch for val loss diverging upward while train loss drops

### Model Selection
- Early stopping on validation ADE (patience=7)
- Best model checkpoint saved to `results/best_model.pt`

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **ADE** | Average displacement error across all horizon steps |
| **ADE @h1/h6/hmax** | ADE at specific horizon steps (1-step, 6-step, max) |
| **FDE** | Final displacement error at the last horizon step (H-1) |
| **CV ADE / CV FDE** | Constant-velocity baseline ADE and FDE |
| **Beat CV rate** | Fraction of (player, step) pairs where model < CV error |
| **Beat CV FDE rate** | Fraction of players where model FDE < CV FDE |
| **Delta gain / CV** | `CV_ADE - model_ADE` (positive = model is better) |
| **Mean residual norm** | Average magnitude of the learned residual |

## Structure

- `main.py` — training/evaluation entrypoint and configuration (`Config` dataclass)
- `sportsmot/data.py` — MOT parsing, homography projection, DINOv2/ResNet crop embeddings, graph construction
- `sportsmot/model.py` — GATv2 + bidirectional GRU + scene attention + trajectory head
- `sportsmot/train.py` — batch construction, trajectory augmentation, training step, evaluation metrics

### Scripts

| Script | Purpose |
|--------|---------|
| `scripts/bootstrap_homography.py` | Creates image→court homographies from `seqinfo.ini` |
| `scripts/bootstrap_event_labels.py` | Heuristic attacker/defender role labels per frame |
| `scripts/filter_volleyball_sequences.py` | Filters SportsMOT sequences to volleyball-only |
| `scripts/mot_to_coco.py` | Converts MOT annotations to COCO JSON format |
| `scripts/sportsmot_to_contacts.py` | Detects ball-contact events via multi-signal confidence |
| `scripts/sportsmot_to_trackeval.py` | Copies GT/tracker outputs for TrackEval benchmarking |

## Data Layout

```
dataset/
  calibration/<seq_name>.npy    # homography matrices (optional)
  train/<seq_name>/
    gt/gt.txt                   # MOT format: frame,id,x,y,w,h,conf,class,vis
    img1/*.jpg                  # frame images
    seqinfo.ini
  val/<seq_name>/...
  test/<seq_name>/...
splits_txt/
  train.txt                    # sequence names, one per line
  val.txt
  test.txt
```

## Run

1. Install dependencies:

```bash
pip install torch torchvision torch_geometric numpy scipy opencv-python
```

2. Train:

```bash
python main.py
```

Default config: 8 train / 6 val sequences, window=20, horizon=12, k=6, 30 epochs,
DINOv2 backbone, lr=5e-4.

## Notes

- Visual backbone (DINOv2 or ResNet-18) is frozen; only the projection MLP is trainable.
- DINOv2 is downloaded from `torch.hub` on first run (requires internet).
- To use ResNet-18 instead, set `cnn_backbone="resnet18"` in the config.
- Homography files go in `dataset/calibration/<seq_name>.npy`. If absent, pixel coordinates are used with a default pos_scale of 15.0m.
- Train/val/test splits have zero overlap at both sequence and video level (12/13/24 disjoint source videos).
- If training is slow on CPU, lower `max_train_sequences` or increase `eval_stride`.
