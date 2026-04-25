"""
Data utilities: MOT parsing, homography projection, frame/crop loading,
optional DINOv2 or ResNet-18 embeddings, and graph feature helpers.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from scipy.spatial.distance import cdist

try:
    from torchvision import transforms
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False


# Module-level singletons — shared across all MOTDataset instances.
_SHARED_CNN: Dict[str, torch.nn.Module] = {}
_SHARED_CNN_DIM: Dict[str, int] = {}
_SHARED_CNN_CACHE: Dict[Tuple[str, int, int], np.ndarray] = {}  # (seq_name, frame, track)


def _load_dinov2(device: str = "cpu") -> Tuple[torch.nn.Module, int]:
    """Load DINOv2 ViT-S/14 from torch.hub (frozen, singleton)."""
    key = "dinov2"
    if key not in _SHARED_CNN:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
        model.eval()
        model.to(device)
        _SHARED_CNN[key] = model
        _SHARED_CNN_DIM[key] = 384
    return _SHARED_CNN[key], _SHARED_CNN_DIM[key]


def _load_resnet18(device: str = "cpu") -> Tuple[torch.nn.Module, int]:
    """Load ResNet-18 (frozen, singleton) as fallback."""
    key = "resnet18"
    if key not in _SHARED_CNN:
        from torchvision.models import ResNet18_Weights, resnet18
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        backbone.eval()
        model = torch.nn.Sequential(*list(backbone.children())[:-1]).to(device)
        _SHARED_CNN[key] = model
        _SHARED_CNN_DIM[key] = 512
    return _SHARED_CNN[key], _SHARED_CNN_DIM[key]


class MOTDataset:
    """Sequence-level SportsMOT loader with optional CNN embeddings."""

    def __init__(
        self,
        dataset_root: Path,
        seq_name: str,
        use_cnn_backbone: bool = True,
        cnn_backbone: str = "dinov2",
        device: str = "cpu",
    ):
        self.dataset_root = Path(dataset_root)
        self.seq_name = seq_name
        self.device = device
        self.use_cnn_backbone = use_cnn_backbone
        self.cnn_backbone_name = cnn_backbone

        self.seq_dir = self._find_sequence_dir()
        self.seqinfo = self._load_seqinfo()
        self.tracks = self._load_tracks()
        self.homography = self._load_homography()

        self.frame_cache: Dict[int, np.ndarray] = {}
        # Use global CNN cache shared across all datasets.
        self.cnn_cache = _SHARED_CNN_CACHE

        if self.use_cnn_backbone:
            if not HAS_TORCHVISION:
                raise ModuleNotFoundError(
                    "torchvision is required when use_cnn_backbone=True"
                )
            if cnn_backbone == "dinov2":
                self.cnn, self.cnn_feature_dim = _load_dinov2(device)
                # DINOv2 expects 224×224 with ImageNet normalization.
                self.transform = transforms.Compose(
                    [
                        transforms.ToTensor(),
                        transforms.Resize((224, 224), antialias=True),
                        transforms.Normalize(
                            mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225],
                        ),
                    ]
                )
            else:
                self.cnn, self.cnn_feature_dim = _load_resnet18(device)
                self.transform = transforms.Compose(
                    [
                        transforms.ToTensor(),
                        transforms.Normalize(
                            mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225],
                        ),
                    ]
                )
        else:
            self.cnn = None
            self.cnn_feature_dim = 0
            self.transform = None

    def _find_sequence_dir(self) -> Path:
        for split in ["train", "val", "test"]:
            candidate = self.dataset_root / split / self.seq_name
            if candidate.exists():
                return candidate
        raise ValueError(f"Sequence {self.seq_name} not found under {self.dataset_root}")

    def _load_seqinfo(self) -> Dict[str, int]:
        seqinfo_path = self.seq_dir / "seqinfo.ini"
        if not seqinfo_path.exists():
            return {"imWidth": 1920, "imHeight": 1080, "frameRate": 25, "seqLength": 0}

        info: Dict[str, int] = {}
        with open(seqinfo_path, "r", encoding="utf-8") as f:
            for line in f:
                if "=" not in line:
                    continue
                k, v = line.strip().split("=", 1)
                try:
                    info[k] = int(v)
                except ValueError:
                    continue
        return info

    def _load_tracks(self) -> Dict[int, Dict[int, Dict[str, float]]]:
        """
        Parse MOT rows:
        frame, id, x, y, w, h, conf/valid, class, visibility, ...
        """
        gt_path = self.seq_dir / "gt" / "gt.txt"
        if not gt_path.exists():
            return {}

        tracks: Dict[int, Dict[int, Dict[str, float]]] = {}
        with open(gt_path, "r", encoding="utf-8") as f:
            for raw in f:
                parts = raw.strip().split(",")
                if len(parts) < 8:
                    continue

                frame_id = int(parts[0])
                track_id = int(parts[1])
                x, y, w, h = map(float, parts[2:6])
                valid_or_conf = float(parts[6])
                visibility = float(parts[8]) if len(parts) > 8 else 1.0

                if valid_or_conf <= 0.0 or visibility < 0.2:
                    continue

                tracks.setdefault(track_id, {})[frame_id] = {
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "visibility": visibility,
                    "valid": valid_or_conf,
                }
        return tracks

    def _load_homography(self) -> Optional[np.ndarray]:
        calib_dir = self.dataset_root / "calibration"
        if not calib_dir.exists():
            return None

        npy = calib_dir / f"{self.seq_name}.npy"
        txt = calib_dir / f"{self.seq_name}.txt"
        if npy.exists():
            return np.load(npy).astype(np.float32)
        if txt.exists():
            return np.loadtxt(txt).astype(np.float32)
        return None

    def get_visible_tracks(self, frame_id: int) -> List[int]:
        return sorted([tid for tid, frames in self.tracks.items() if frame_id in frames])

    def get_frame(self, frame_id: int) -> np.ndarray:
        if frame_id in self.frame_cache:
            return self.frame_cache[frame_id]

        fp = self.seq_dir / "img1" / f"{frame_id:06d}.jpg"
        if not fp.exists():
            h = self.seqinfo.get("imHeight", 1080)
            w = self.seqinfo.get("imWidth", 1920)
            frame = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            frame = cv2.imread(str(fp))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        self.frame_cache[frame_id] = frame
        return frame

    def project_point(self, x: float, y: float) -> Tuple[float, float]:
        if self.homography is None:
            return x, y
        p = np.array([x, y, 1.0], dtype=np.float32)
        q = self.homography @ p
        if abs(q[2]) < 1e-6:
            return x, y
        return float(q[0] / q[2]), float(q[1] / q[2])

    def extract_player_crop(
        self, frame_id: int, track_id: int, pad_ratio: float = 0.15,
    ) -> Optional[torch.Tensor]:
        if not self.use_cnn_backbone or self.cnn is None or self.transform is None:
            return None
        if track_id not in self.tracks or frame_id not in self.tracks[track_id]:
            return None

        box = self.tracks[track_id][frame_id]
        x, y, w, h = int(box["x"]), int(box["y"]), int(box["w"]), int(box["h"])
        frame = self.get_frame(frame_id)

        # Add padding around the bbox to capture context.
        pw, ph = int(w * pad_ratio), int(h * pad_ratio)
        x1, y1 = max(0, x - pw), max(0, y - ph)
        x2, y2 = min(frame.shape[1], x + w + pw), min(frame.shape[0], y + h + ph)
        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]
        if self.cnn_backbone_name != "dinov2":
            # ResNet-18: fixed crop size.
            crop = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR)
        else:
            # DINOv2: transform handles resize to 224×224.
            crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
        return self.transform(crop).unsqueeze(0)

    def get_cnn_embedding(self, frame_id: int, track_id: int) -> Optional[np.ndarray]:
        if not self.use_cnn_backbone or self.cnn is None:
            return None

        key = (self.seq_name, frame_id, track_id)
        if key in self.cnn_cache:
            return self.cnn_cache[key]

        crop = self.extract_player_crop(frame_id, track_id)
        if crop is None:
            return None

        with torch.no_grad():
            # Run CNN on the device the shared model lives on (CPU for DINOv2).
            cnn_device = next(self.cnn.parameters()).device
            inp = crop.to(cnn_device)
            if self.cnn_backbone_name == "dinov2":
                # DINOv2 returns [B, D] class token embedding directly.
                vec = self.cnn(inp).cpu().numpy()[0].astype(np.float32)
            else:
                # ResNet-18 returns [B, 512, 1, 1].
                emb = self.cnn(inp).squeeze(-1).squeeze(-1)
                vec = emb.cpu().numpy()[0].astype(np.float32)

        self.cnn_cache[key] = vec
        return vec

    def precompute_cnn_embeddings(self, batch_size: int = 64) -> int:
        """Pre-extract CNN embeddings for all (frame, track) pairs in batched mode.

        Processes frame-by-frame to avoid loading all images into RAM at once.
        """
        if not self.use_cnn_backbone or self.cnn is None:
            return 0

        # Group uncached pairs by frame_id so each image is loaded exactly once.
        from collections import defaultdict
        frame_to_tracks: dict = defaultdict(list)
        for tid, frames in self.tracks.items():
            for fid in frames:
                key = (self.seq_name, fid, tid)
                if key not in self.cnn_cache:
                    frame_to_tracks[fid].append(tid)
        if not frame_to_tracks:
            return 0

        cnn_device = next(self.cnn.parameters()).device
        extracted = 0
        sorted_fids = sorted(frame_to_tracks.keys())

        crops_batch = []
        keys_batch = []

        for fid in sorted_fids:
            tids = frame_to_tracks[fid]
            for tid in tids:
                crop = self.extract_player_crop(fid, tid)
                if crop is not None:
                    crops_batch.append(crop)
                    keys_batch.append((self.seq_name, fid, tid))

                if len(crops_batch) >= batch_size:
                    batch_tensor = torch.cat(crops_batch, dim=0).to(cnn_device)
                    with torch.no_grad():
                        if self.cnn_backbone_name == "dinov2":
                            vecs = self.cnn(batch_tensor).cpu().numpy().astype(np.float32)
                        else:
                            vecs = self.cnn(batch_tensor).squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float32)
                    for j, key in enumerate(keys_batch):
                        self.cnn_cache[key] = vecs[j]
                    extracted += len(keys_batch)
                    crops_batch.clear()
                    keys_batch.clear()

            # Evict frame from cache after processing all its tracks.
            self.frame_cache.pop(fid, None)

        # Flush remaining crops.
        if crops_batch:
            batch_tensor = torch.cat(crops_batch, dim=0).to(cnn_device)
            with torch.no_grad():
                if self.cnn_backbone_name == "dinov2":
                    vecs = self.cnn(batch_tensor).cpu().numpy().astype(np.float32)
                else:
                    vecs = self.cnn(batch_tensor).squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float32)
            for j, key in enumerate(keys_batch):
                self.cnn_cache[key] = vecs[j]
            extracted += len(keys_batch)

        return extracted


def build_knn_graph(positions: np.ndarray, k: int = 6, add_self_loops: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    if positions.shape[0] == 0:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0,), dtype=np.float32)

    d = cdist(positions, positions, metric="euclidean")
    edges: List[List[int]] = []
    dists: List[float] = []
    n = positions.shape[0]

    # Self-loops first.
    if add_self_loops:
        for i in range(n):
            edges.append([i, i])
            dists.append(0.0)

    for i in range(n):
        nbrs = np.argsort(d[i])[1 : min(k + 1, n)]
        for j in nbrs:
            edges.append([i, j])
            dists.append(float(d[i, j]))

    if len(edges) == 0:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0,), dtype=np.float32)

    return np.asarray(edges, dtype=np.int64).T, np.asarray(dists, dtype=np.float32)


def compute_edge_features(
    positions: np.ndarray,
    velocities: np.ndarray,
    edge_index: np.ndarray,
    cnn_embeddings: Optional[np.ndarray] = None,
    accelerations: Optional[np.ndarray] = None,
    visibilities: Optional[np.ndarray] = None,
    prev_positions: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Edge features: dist, dx, dy, relative speed, heading angle,
    motion alignment, accel_diff, vis_min, vis_max,
    delta_dist, delta_heading, [visual_similarity]."""
    base_feats = 11  # +2 temporal delta features
    n_feats = base_feats + (1 if cnn_embeddings is not None else 0)
    if edge_index.shape[1] == 0:
        return np.zeros((0, n_feats), dtype=np.float32)

    src, dst = edge_index
    rel = positions[dst] - positions[src]
    dist = np.linalg.norm(rel, axis=1, keepdims=True)
    rel_speed = np.linalg.norm(velocities[dst] - velocities[src], axis=1, keepdims=True)

    # Heading angle of relative position (atan2, range [-pi, pi] / pi → [-1, 1]).
    heading = np.arctan2(rel[:, 1:2], rel[:, 0:1]) / np.pi

    # Motion alignment: dot(relative_pos_unit, avg_velocity).
    dist_safe = np.clip(dist, 1e-6, None)
    rel_unit = rel / dist_safe
    avg_vel = 0.5 * (velocities[src] + velocities[dst])
    alignment = np.sum(rel_unit * avg_vel, axis=1, keepdims=True)

    # Acceleration difference norm.
    if accelerations is not None:
        accel_diff = np.linalg.norm(accelerations[dst] - accelerations[src], axis=1, keepdims=True)
    else:
        accel_diff = np.zeros((len(src), 1), dtype=np.float32)

    # Visibility pair features.
    if visibilities is not None:
        vis_s = visibilities[src].reshape(-1, 1)
        vis_d = visibilities[dst].reshape(-1, 1)
        vis_min = np.minimum(vis_s, vis_d)
        vis_max = np.maximum(vis_s, vis_d)
    else:
        vis_min = np.ones((len(src), 1), dtype=np.float32)
        vis_max = np.ones((len(src), 1), dtype=np.float32)

    feats = [dist, rel, rel_speed, heading, alignment, accel_diff, vis_min, vis_max]

    # Temporal delta features: how pairwise distance and heading changed
    # from the previous frame (convergence / divergence signal).
    if prev_positions is not None:
        prev_rel = prev_positions[dst] - prev_positions[src]
        prev_dist = np.linalg.norm(prev_rel, axis=1, keepdims=True)
        delta_dist = dist - prev_dist  # negative = converging
        prev_heading = np.arctan2(prev_rel[:, 1:2], prev_rel[:, 0:1]) / np.pi
        delta_heading = heading - prev_heading
        # Wrap to [-1, 1] (already in pi-normalized space).
        delta_heading = (delta_heading + 1.0) % 2.0 - 1.0
    else:
        delta_dist = np.zeros((len(src), 1), dtype=np.float32)
        delta_heading = np.zeros((len(src), 1), dtype=np.float32)
    feats.extend([delta_dist, delta_heading])

    if cnn_embeddings is not None:
        emb_s = cnn_embeddings[src]
        emb_d = cnn_embeddings[dst]
        cos_sim = np.sum(emb_s * emb_d, axis=1, keepdims=True)
        feats.append(cos_sim)

    return np.concatenate(feats, axis=1).astype(np.float32)


def to_torch_geometric(
    node_feat: np.ndarray,
    edge_index: np.ndarray,
    edge_attr: np.ndarray,
    mask: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(node_feat.astype(np.float32))
    ei = torch.from_numpy(edge_index.astype(np.int64))
    ea = torch.from_numpy(edge_attr.astype(np.float32))
    m = torch.from_numpy(mask.astype(bool))
    return x, ei, ea, m
