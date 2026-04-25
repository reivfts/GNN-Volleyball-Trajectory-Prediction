# How the Code Works — Full Explanation

This document explains everything the codebase does, from raw data to final predictions, in enough detail that you can understand every design choice and every line of code without needing to read anything else.

---

## 0. Background Concepts

Before diving into the code, here are the foundational ideas the project builds on. If you already know these, skip to Section 1.

### 0.1 Graphs

A **graph** is a data structure made of **nodes** (also called vertices) and **edges** (connections between nodes). In this project, each player on the court is a node, and edges connect nearby players. A graph is a natural way to represent a volleyball game because:
- The number of visible players changes from frame to frame (some leave or enter the camera view)
- There's no natural "order" to players (unlike pixels in an image or words in a sentence)
- Interactions are pairwise — what player A does depends on where player B is relative to them

Each node can carry a **feature vector** — a list of numbers describing that player (position, velocity, appearance). Each edge can also carry features describing the relationship between two players (distance, relative speed, whether they're converging or diverging).

### 0.2 Neural Networks (the 30-second version)

A neural network is a function with millions of adjustable numbers (called **parameters** or **weights**). You feed it input data, it produces a prediction, you compare that prediction to the correct answer using a **loss function** (a measure of how wrong it was), and then you adjust the weights slightly to make the loss smaller. This process is called **backpropagation** — computing how each weight contributed to the error and nudging it in the opposite direction. Repeating this thousands of times across many examples is **training**.

A **layer** is one step of computation — typically a matrix multiplication (linear layer) followed by a nonlinear function (activation). Stacking multiple layers lets the network learn complex, hierarchical representations.

### 0.3 Graph Neural Networks (GNNs)

A regular neural network processes a fixed-size input (e.g., an image is always 224×224). A **Graph Neural Network** processes a graph of arbitrary size. It works through **message passing**: each node collects information from its neighbors, combines it with its own features, and produces an updated embedding. After one round of message passing, each node knows about its immediate neighbors. After two rounds, it knows about its neighbors' neighbors (2-hop neighborhood). The key idea is that the same learned function is applied at every node, so the network generalizes across different graph sizes and structures.

### 0.4 Attention

**Attention** is a mechanism where the model learns to assign different importance weights to different inputs. Instead of treating all neighbors equally (like a simple mean), attention lets the model focus on the most relevant ones. For example, in volleyball, the player who is about to set the ball is more relevant to the spiker's trajectory than a back-row player standing still.

In a **Graph Attention Network (GAT)**, when updating node A's embedding, the model computes a learned score for each neighbor B (based on A's features, B's features, and optionally the edge features between them). These scores are normalized with softmax to sum to 1, then used as weights when summing neighbor information.

**Multi-head attention** runs multiple attention mechanisms in parallel, each learning different "aspects" of relevance. With 4 heads, one head might focus on proximity, another on motion direction, etc. The results are combined (either concatenated or averaged) into the final output.

### 0.5 GATv2 vs GAT

The original GAT (2018) computes attention using a static ranking — the attention score for neighbor B depends on B's features but not on the specific query from A. **GATv2** (2022) fixes this by applying the attention function to the _concatenation_ of both nodes' features before the learned scoring vector, making the attention **dynamic** — the same neighbor can get different attention from different query nodes. This is strictly more expressive. The attention coefficient for node $i$ attending to neighbor $j$ with edge features $e_{ij}$ is:

$$\alpha_{ij} = \frac{\exp\left(\mathbf{a}^\top \text{LeakyReLU}\left(\mathbf{W}[\mathbf{h}_i \| \mathbf{h}_j \| \mathbf{e}_{ij}]\right)\right)}{\sum_{k \in \mathcal{N}(i)} \exp\left(\mathbf{a}^\top \text{LeakyReLU}\left(\mathbf{W}[\mathbf{h}_i \| \mathbf{h}_k \| \mathbf{e}_{ik}]\right)\right)}$$

where $\mathbf{h}_i$ is node $i$'s feature vector, $\mathbf{W}$ is a learned weight matrix, $\mathbf{a}$ is a learned scoring vector, $\|$ is concatenation, and $\mathcal{N}(i)$ is the set of node $i$'s neighbors.

### 0.6 Recurrent Neural Networks and GRU

A **Recurrent Neural Network (RNN)** processes sequences one step at a time, maintaining a hidden state that carries information forward. At each step, the hidden state is updated based on the current input and the previous hidden state. This lets the network capture temporal patterns (e.g., "the player was accelerating, then slowed down").

A **GRU (Gated Recurrent Unit)** is a specific type of RNN with two learned gates:
- **Update gate** ($z_t$): Controls how much of the old hidden state to keep vs. replace with new information. When the player is moving steadily, the gate learns to keep the state stable; when something changes (direction shift), it allows a larger update.
- **Reset gate** ($r_t$): Controls how much of the old hidden state to use when computing the proposed new state. This lets the network "forget" irrelevant history.

$$z_t = \sigma(\mathbf{W}_z [\mathbf{h}_{t-1} \| \mathbf{x}_t])$$
$$r_t = \sigma(\mathbf{W}_r [\mathbf{h}_{t-1} \| \mathbf{x}_t])$$
$$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_h [r_t \odot \mathbf{h}_{t-1} \| \mathbf{x}_t])$$
$$\mathbf{h}_t = (1 - z_t) \odot \mathbf{h}_{t-1} + z_t \odot \tilde{\mathbf{h}}_t$$

where $\sigma$ is the sigmoid function, $\odot$ is element-wise multiplication, $\mathbf{x}_t$ is the input at time $t$, and $\mathbf{h}_t$ is the hidden state.

GRU vs LSTM: An LSTM has 3 gates and a separate cell state, totaling more parameters. GRU achieves comparable performance with fewer parameters — appropriate for this project's data size (~160 training windows per epoch).

A **bidirectional GRU** runs two GRUs: one reads the sequence forward (frame 1→20), the other reads it backward (frame 20→1). Their outputs are concatenated, so each frame's representation knows about the entire sequence.

A **2-layer GRU** stacks two GRUs: the output sequence of the first GRU becomes the input sequence of the second. This lets the model learn more abstract temporal patterns — the first layer might capture velocity trends, the second might capture play-level patterns.

### 0.7 DINOv2

**DINOv2** is a vision model trained by Meta (Facebook) using **self-supervised learning** — it learns to understand images without any human-provided labels. The training method is **self-distillation**: a "teacher" network and a "student" network see different augmented views of the same image, and the student learns to produce the same output as the teacher. Over millions of images, the model discovers meaningful visual concepts (object shapes, textures, poses, spatial relationships) without being told what to look for.

**ViT-S/14** means:
- **ViT** = Vision Transformer — the model architecture. It splits an image into patches and processes them with a Transformer (the same architecture behind GPT and BERT, but for images instead of text).
- **S** = Small — the model size (21M parameters). There are also Base (86M) and Large (300M) variants.
- **/14** = patch size 14×14 pixels. A 224×224 image becomes 16×16 = 256 patches, each treated as a "token" by the Transformer.

The model outputs a **384-dimensional class token** — a single vector that summarizes the entire image. For a player crop, this 384-d vector encodes the player's pose (standing, jumping, reaching), jersey appearance, body orientation, and relationship to nearby court features. This is much richer than hand-engineered features like "bounding box height."

### 0.8 The Constant Velocity (CV) Baseline

The simplest trajectory prediction is: assume the player keeps moving at their current velocity forever. If a player is at position $(x, y)$ with velocity $(v_x, v_y)$, then their predicted position at time step $h$ in the future is:

$$\hat{p}_{t+h} = p_t + h \cdot \mathbf{v}_t$$

This is surprisingly effective for short horizons (players don't change direction every frame) but breaks down when players stop, turn, jump, or react to the ball. The GNN's job is to learn the _corrections_ to this baseline — what CV gets wrong — rather than learning the full trajectory from scratch.

### 0.9 Smooth L1 Loss (Huber Loss)

The loss function measures how wrong the model's predictions are. **Smooth L1** is:

$$\text{SmoothL1}(x) = \begin{cases} 0.5 x^2 & \text{if } |x| < 1 \\ |x| - 0.5 & \text{otherwise} \end{cases}$$

For small errors ($|x| < 1$), it behaves like squared error (MSE) — smooth and differentiable. For large errors, it behaves like absolute error (L1) — linear, so outliers don't dominate the gradient. This matters because occasionally a player makes a sudden, unpredictable move (e.g., a dive). With pure MSE, that one large error would produce a huge gradient that destabilizes training. Smooth L1 handles these outliers gracefully.

### 0.10 Residual Connections

A **residual connection** (or skip connection) adds the input of a layer directly to its output: $\text{output} = f(x) + x$. This means the layer only needs to learn the _difference_ from the input, not the full transformation. It solves the **vanishing gradient problem** — in deep networks, gradients can become vanishingly small as they propagate backward through many layers, making early layers nearly impossible to train. The skip connection provides a "highway" for gradients to flow directly backward, enabling much deeper networks.

### 0.11 LayerNorm

**Layer Normalization** normalizes the values within each feature vector to have zero mean and unit variance, then applies learned scale and shift parameters. This stabilizes training by preventing the distribution of activations from drifting across layers (the **internal covariate shift** problem). Without it, earlier layers must constantly adapt to the changing distribution produced by later layers.

---

## 1. The Problem

You have volleyball match videos that have been processed by a multi-object tracker (MOT). The tracker produces a text file per video clip listing every player's bounding box (position + size) at every frame. The goal is: **given 20 frames of tracked player positions, predict where each player will be at each of the next 12 frames** (about half a second into the future at 25fps).

Mathematically, the model learns a function $f_\theta$ parameterized by weights $\theta$ such that:

$$\hat{\mathbf{y}}_{n,h} = \mathbf{v}_n \cdot h + f_\theta\left(\text{graph sequence}\right)_{n,h}$$

where $\hat{\mathbf{y}}_{n,h}$ is the predicted displacement of player $n$ at future step $h$, $\mathbf{v}_n \cdot h$ is the constant-velocity baseline, and $f_\theta$ outputs a 2D residual correction for each player at each step. The model is trained to minimize:

$$\mathcal{L} = \frac{1}{|\mathcal{V}|} \sum_{(n,h) \in \mathcal{V}} w_h \cdot \text{SmoothL1}\left(\hat{\mathbf{y}}_{n,h}, \mathbf{y}_{n,h}\right)$$

where $\mathcal{V}$ is the set of valid (player, step) pairs with ground truth, $w_h$ linearly increases from 1.0 to 2.0 across the horizon, and $\mathbf{y}_{n,h}$ is the true displacement.

The simplest prediction is "constant velocity" (CV) — assume each player keeps moving at their current speed and direction. The GNN's job is to learn corrections (residuals) on top of this CV baseline by reasoning about player interactions, formations, and visual appearance.

---

## 2. Data Pipeline (`sportsmot/data.py`)

### 2.1 Loading a Sequence

Each video clip is a "sequence" stored as a folder:
```
dataset/train/v_xxxxx_c001/
  gt/gt.txt       ← player bounding boxes per frame (MOT format)
  img1/000001.jpg ← frame images
  seqinfo.ini     ← metadata (resolution, frame rate, length)
```

The `MOTDataset` class loads one sequence. It:
1. Reads `seqinfo.ini` for image dimensions and frame rate (defaults to 1920×1080 at 25fps if the file is missing).
2. Parses `gt/gt.txt` — each line is `frame, trackID, x, y, w, h, confidence, class, visibility`. It filters out invalid detections (confidence ≤ 0 or visibility < 0.2). Low-visibility detections are discarded because they're unreliable — the tracker isn't confident the bounding box is correct, so including them would add noise. The result is a nested dictionary: `tracks[trackID][frameID] → {x, y, w, h, visibility}`.
3. Optionally loads a **homography matrix** from `dataset/calibration/<seq_name>.npy`. This is a 3×3 matrix that transforms pixel coordinates into real-world court coordinates (meters). Without homography, a player far from the camera moves fewer pixels per meter than a player close to the camera. The projection is:

$$\begin{bmatrix} x' \\ y' \\ w' \end{bmatrix} = \mathbf{H} \begin{bmatrix} x_\text{px} \\ y_\text{px} \\ 1 \end{bmatrix}, \quad (x_\text{court}, y_\text{court}) = \left(\frac{x'}{w'}, \frac{y'}{w'}\right)$$

The code handles the degenerate case where $w' \approx 0$ (point at infinity) by falling back to the original pixel coordinates.

### 2.2 Visual Embeddings (CNN)

For each player in each frame, the system extracts a cropped image of that player from the video frame. The crop is the bounding box plus **15% padding** on each side — this padding captures context around the player (the ball, nearby court lines, other players partially in frame) that helps the vision model understand the player's situation, not just their body.

The crop is resized to **224×224 pixels** (DINOv2's native input resolution — the ViT was trained on this size) and normalized with ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]). It's then passed through a frozen **DINOv2 ViT-S/14** model. DINOv2 outputs its **class token** — a single 384-dimensional vector that summarizes the entire crop. This vector captures the player's pose, jersey color, body orientation, and spatial context.

**Singleton pattern**: The DINOv2 model is loaded once in a module-level variable (`_SHARED_CNN`) and shared across all `MOTDataset` instances. Without this, loading 14 sequences would load 14 copies of DINOv2 (each ~80MB), wasting GPU memory.

**Caching**: Embeddings are stored in a global dictionary `_SHARED_CNN_CACHE` keyed by `(sequence_name, frame_id, track_id)`. Once extracted, they're never recomputed. With ~106K total (frame, player) pairs across 14 sequences, the cache occupies approximately 106K × 384 × 4 bytes ≈ 155 MB of RAM.

**Batched pre-extraction**: Before training begins, `precompute_cnn_embeddings()` extracts all embeddings in batches of 64 crops at a time (much faster than one-by-one). It processes frame-by-frame so only one image is loaded into RAM at a time, and evicts each frame from the frame cache (`self.frame_cache.pop(fid, None)`) immediately after processing all its tracks.

The frozen backbone is never trained — only a small trainable projection MLP inside the model (384 → 256 → 128) compresses these features. Freezing prevents **catastrophic forgetting** (fine-tuning on a small dataset would overwrite the general visual knowledge DINOv2 learned from millions of images) and saves GPU memory (DINOv2's 21M parameters would need gradients stored).

If DINOv2 isn't available, the system falls back to a frozen ResNet-18 (512-d output, crops resized to 128×256).

### 2.3 Graph Construction

At each frame, the visible players form the **nodes** of a graph. Edges connect nearby players using **k-nearest neighbors (k=6)** based on their court positions. Self-loops are also added so each player can attend to its own features during message passing.

**How kNN works in the code**: The function `build_knn_graph()` computes all pairwise Euclidean distances using `scipy.spatial.distance.cdist`. For each player, it sorts the distances and connects to the k closest other players. Self-loops are added separately before the kNN edges — they don't count toward the k budget. This means each player has between k+1 (self + k neighbors) and fewer edges if there aren't enough visible players. Why **k=6**: a volleyball game has 12 players (2 teams of 6). With k=6, each player connects to approximately half the court, including players from both teams.

**Directed edges**: The graph is directed — edge $i \rightarrow j$ and edge $j \rightarrow i$ are separate, each with their own feature vector. This matters because the relationship is not symmetric: "player A is approaching player B from the left" is different from "player B is approaching player A from the right."

**Node features** (per player, per frame) — a 394-dimensional vector with this exact memory layout:

```
[CNN_0, CNN_1, ..., CNN_383, cx, cy, vx, vy, speed, ax, ay, w, h, vis]
 ├─── 384 dims: DINOv2 ───┤ ├──────────── 10 dims: scalars ──────────┤
```

The components:
- **CNN embedding** (384-d): DINOv2 class token, L2-normalized before caching (divided by its own magnitude so all embeddings lie on the unit sphere — this prevents embedding magnitude from dominating the kinematic scalars)
- **Position** (cx, cy): Center of bounding box, projected to court meters via homography, then divided by a scale factor (15m for calibrated sequences, or the image diagonal $\sqrt{W^2 + H^2}$ for uncalibrated). The scale factor keeps values roughly in the range [-1, 1].
- **Velocity** (vx, vy): Smoothed over the last 3 frames (see Section 3.2 for the formula). Divided by `vel_scale` (1.0 for calibrated, pos_scale/fps for uncalibrated).
- **Speed**: $\sqrt{v_x^2 + v_y^2}$, divided by the same vel_scale.
- **Acceleration** (ax, ay): Second-order finite difference of position (see Section 3.2). Divided by vel_scale.
- **Bounding box size** (w, h): Normalized by image width and height respectively. These give the model the player's apparent size, which correlates with distance from camera and player pose (crouching vs. jumping).
- **Visibility**: The tracker's confidence score for this detection, clipped to [0, 1].

After the CNN projection inside the model (384 → 128), the effective node feature dimension becomes 128 + 10 = **138**.

**Edge features** (per pair of connected players) — 12 values when CNN is enabled, 11 without:

| Index | Feature | Range | Normalized by |
|-------|---------|-------|---------------|
| 0 | Euclidean distance | [0, ∞) | pos_scale |
| 1 | Relative dx | (-∞, ∞) | pos_scale |
| 2 | Relative dy | (-∞, ∞) | pos_scale |
| 3 | Relative speed | [0, ∞) | pos_scale |
| 4 | Heading angle | [-1, 1] | Already normalized (atan2/π) |
| 5 | Motion alignment | (-∞, ∞) | pos_scale |
| 6 | Acceleration difference | [0, ∞) | pos_scale |
| 7 | Visibility min | [0, 1] | Already bounded |
| 8 | Visibility max | [0, 1] | Already bounded |
| 9 | Delta distance | (-∞, ∞) | pos_scale |
| 10 | Delta heading | [-1, 1] | Already normalized (wrapped) |
| 11 | CNN cosine similarity | [-1, 1] | Already bounded |

Features 0, 1, 2, 3, 5, 6, 9 are divided by `pos_scale` (15m or image diagonal). Features 4, 7, 8, 10, 11 are inherently bounded and don't need scaling. The normalization ensures all edge features are roughly in the same numerical range, preventing any single feature from dominating the learned edge representations.

### 2.4 NumPy-to-PyTorch Conversion

The function `to_torch_geometric()` converts the numpy arrays into PyTorch tensors:
- Node features → `torch.float32` tensor
- Edge index → `torch.int64` tensor (shape [2, E] where E is the number of edges)
- Edge attributes → `torch.float32` tensor (shape [E, 12])
- Mask → `torch.bool` tensor

This is the bridge between the numpy-based data pipeline and the PyTorch-based model.

---

## 3. Batch Construction & Labels (`sportsmot/train.py` — `build_temporal_batch`)

A training sample is a **window** of T=20 consecutive frames from one sequence.

### 3.1 What It Returns

For each window, the function produces:
- `frames_data` — a list of 20 graph snapshots (one per frame), each containing node features (`x`), edge indices (`edge_index`), edge attributes (`edge_attr`), a boolean mask (`mask`) of which players are visible, the canonical list of track IDs, and the raw positions as a tensor
- `targets_traj [T, N, H, 2]` — the ground truth: for each frame t, each player n, and each future step h (1..12), the actual (dx, dy) displacement from frame t to frame t+h in court meters
- `baseline_traj [T, N, H, 2]` — the constant-velocity prediction: `velocity × h` for each step
- `target_mask [T, N, H]` — boolean mask indicating which entries have valid ground truth (a player might disappear before frame t+h)
- `frame_mask [T, N]` — boolean mask of which players are visible at each frame t

### 3.2 How Node Features Are Computed

**Player set**: The function first scans all 20 frames to find the **union** of every player visible in any frame. This union becomes the canonical player list (sorted by track ID). If a player appears in frames 5-15 but not 1-4 or 16-20, they're still allocated a slot in the [T, N, ...] arrays — they just get zero features and `mask=False` at those frames. This fixed-N layout lets the model track the same player across frames (player index 3 is always the same person).

**Velocity computation** — multi-frame smoothing:

For each visible player at frame $t$, velocity is computed by averaging displacement rates across the last 1, 2, and 3 frames:

$$v_x = \frac{1}{K} \sum_{dt=1}^{3} \frac{x_t - x_{t-dt}}{dt} \quad \text{(only terms where frame } t-dt \text{ exists)}$$

where $K$ is the number of valid terms. For example, if frame $t-1$ and $t-3$ exist but $t-2$ doesn't:
- From dt=1: $(x_t - x_{t-1}) / 1$ — instantaneous velocity
- From dt=3: $(x_t - x_{t-3}) / 3$ — 3-frame average velocity
- Average of these two estimates → smoothed velocity

This approach averages velocity estimates at **different time scales**. The dt=1 estimate is noisy but responsive; the dt=3 estimate is smooth but laggy. Averaging them gives a velocity that's both responsive and noise-resistant. The first frame of each track has zero velocity (no past frames).

**Acceleration computation** — second-order finite difference:

When frames $t-1$ and $t-2$ both exist:
$$a_x = x_t - 2 \cdot x_{t-1} + x_{t-2}$$

This is the discrete second derivative of position — it measures how the velocity is changing. When only frame $t-1$ exists (but not $t-2$), a fallback approximation is used: $a_x = (x_t - x_{t-1}) - v_x$, which is the difference between instantaneous velocity and smoothed velocity.

**CNN embedding retrieval**: Each player's DINOv2 embedding is looked up from the pre-computed cache. If missing (e.g., the crop was too small), a zero vector is used. Embeddings are L2-normalized: $\mathbf{e} \leftarrow \mathbf{e} / \|\mathbf{e}\|_2$ before being concatenated with the scalars. This ensures all DINOv2 vectors have unit magnitude, preventing large embedding norms from drowning out the kinematic scalars.

**Scalar normalization**: The function `_normalize_scalars()` applies the scale factors:

| Feature | Calibrated (homography) | Uncalibrated |
|---------|------------------------|--------------|
| Position (cx, cy) | ÷ 15.0 (meters on a volleyball court) | ÷ image diagonal |
| Velocity (vx, vy) | ÷ 1.0 (already in m/frame) | ÷ (diagonal / fps) |
| Speed | ÷ 1.0 | ÷ (diagonal / fps) |
| Acceleration (ax, ay) | ÷ 1.0 | ÷ (diagonal / fps) |
| Bounding box (w, h) | ÷ image width, ÷ image height | Same |
| Visibility | Clipped to [0, 1] | Same |

### 3.3 How Labels Are Computed

For each player at frame t, the code looks ahead to frames t+1, t+2, ..., t+12. If the player exists at frame t+h, the label is `(position_at_t+h - position_at_t)` — the true displacement in court meters. The CV baseline for the same step is `velocity_at_t × h`. Both labels and baselines exist for all T=20 frames, not just the last frame — this is because the array shape is [T, N, H, 2]. However, during training and evaluation, **only the last frame's labels are used** (see Section 5).

**No future information leaks into the input features.** Velocity is computed only from past frames (t-1, t-2, t-3). The first frame of each sequence has zero velocity because there are no prior frames to reference. Labels look forward, but they're targets — they're only used in the loss function, never fed to the model as input.

### 3.4 Temporal Edge Feature State Tracking

The temporal delta features (delta_dist, delta_heading) require positions from the **previous** frame. The function maintains two state variables as it iterates through the 20 frames:
- `prev_pos` — the position array from the previous frame
- `prev_visible` — the set of track IDs visible in the previous frame

For the first frame in the window, `prev_pos` is `None`, so delta features default to zero (no prior frame to compare against).

**Stale position cleanup**: When a player is invisible in both the current and previous frame, their position is [0, 0] (the default). Computing a delta between two [0, 0] positions would produce meaningless zero deltas. The code handles this by zeroing out the stored positions for players invisible in both frames, so delta features won't be computed from stale data.

### 3.5 Edge Feature Construction

After computing node features, the kNN graph is built from positions of **visible players only** (`pos_np[fm]`). The local kNN indices are then mapped back to the global player indices using `valid_ids[ei_local[0/1]]`.

Edge features are computed by `compute_edge_features()` which calculates all 12 features (see the table in Section 2.3) from the positions, velocities, edge indices, CNN embeddings, accelerations, visibilities, and previous-frame positions. The function handles self-loops naturally — a self-loop has zero distance, zero relative speed, etc.

Edge normalization divides spatial features by the position scale (15m for calibrated, image diagonal for uncalibrated).

### 3.6 Data Augmentation

During training, each window is randomly augmented. The augmentation parameters are sampled once and applied consistently to all 20 frames and all data structures:

**Rotation** (±30° = ±π/6 radians): A random 2D rotation matrix $\mathbf{R}$ is applied to:
- All positions, velocities, and accelerations (multiplied by $\mathbf{R}^\top$)
- All trajectory labels and baselines (using `np.einsum` for batched rotation)
- The position, velocity, and acceleration scalars inside node features (to keep them consistent with the augmented positions)
- Speed is recomputed from the augmented velocity: $\text{speed} = \|\mathbf{v}_\text{aug}\|_2$

Volleyball courts are roughly symmetric, so rotated scenarios represent equally valid games.

**Horizontal flip** (50% probability): The x-component of all directional quantities is negated. Applied after rotation.

**Scale jitter** (uniform in [0.9, 1.1]): All spatial quantities are multiplied by a random factor. This teaches the model to be robust to variations in court scale or camera zoom.

The key property is **consistency** — after augmentation, the node features, edge features, labels, and baselines all describe the same (transformed) physical scenario. If only the labels were rotated but not the positions, the model would learn garbage.

---

## 4. The Model (`sportsmot/model.py`)

The model has four stages: spatial encoding, temporal encoding, scene pooling, and trajectory prediction. The total parameter count is **835,861**.

### 4.1 Spatial Encoding (per frame)

Each frame's graph is processed independently by `encode_frame()`:

**Step 1 — CNN projection**: The 384-d DINOv2 embedding per player is compressed to 128-d by a trainable MLP:

```
384-d → Linear(384, 256) → ReLU → Dropout(0.1) → Linear(256, 128) → 128-d
```

This 128-d projected vector is concatenated with the 10 kinematic scalars → a **138-d** effective node feature. The projection is trained end-to-end with the rest of the model — it learns which aspects of the DINOv2 representation are most useful for trajectory prediction (e.g., body orientation matters more than jersey color).

**Step 2 — Edge MLP**: The raw 12-d edge features are passed through a 2-layer MLP with a **residual connection**:

```
edge_out = edge_in + MLP(edge_in)
MLP: Linear(12, 48) → ReLU → Linear(48, 12)
```

The residual means the MLP learns _additions_ to the raw features, not replacements. The raw distance, heading, and delta features are preserved and enriched with learned nonlinear combinations. This is inspired by the **NRI (Neural Relational Inference)** architecture from Kipf et al. (2018). The expansion factor of 4× (12 → 48 → 12) gives the MLP enough capacity to learn interactions between edge features (e.g., "high distance + high delta_distance = rapidly diverging").

**Step 3 — GAT Layer 1**: The full data flow through the first graph attention block:

```
x (138-d) ─── input_proj ──→ residual (64-d)
    │                              │
    └──→ GATv2Conv(138→64, 4 heads, concat=False, edge_dim=12) ──→ h (64-d)
                                   │
                                   + (add residual)
                                   │
                                   └──→ LayerNorm → ELU → Dropout ──→ h (64-d)
                                                                        │
                     ┌──────────────────────────────────────────────────┘
                     │
                     └──→ h + FFN(h) ──→ LayerNorm ──→ h (64-d)
                              │
                              FFN: Linear(64, 256) → GELU → Dropout → Linear(256, 64) → Dropout
```

Breaking this down:
- `input_proj`: A learned linear layer (138 → 64) that projects the node features to the same dimension as the GAT output, enabling the residual connection. Without this, you can't add the input to the output because they have different sizes.
- `GATv2Conv`: The graph attention layer itself. With `concat=False`, the 4 attention heads compute their outputs independently and then **average** them (rather than concatenating, which would give 4×64 = 256-d). This keeps the output at 64-d. The `add_self_loops=False` setting means the layer doesn't add its own self-loops — they're already present in the kNN graph.
- **Residual + LayerNorm + ELU**: The GAT output is added to the projected input, normalized, and passed through the ELU (Exponential Linear Unit) activation, which is similar to ReLU but allows small negative values: $\text{ELU}(x) = x$ if $x > 0$, else $\alpha(e^x - 1)$ where $\alpha = 1$.
- **FFN (Feed-Forward Network)**: This is the standard Transformer FFN block — an expansion to 4× the hidden dimension (64 → 256), a GELU activation, then compression back (256 → 64). The GELU (Gaussian Error Linear Unit) is a smooth approximation to ReLU: $\text{GELU}(x) = x \cdot \Phi(x)$ where $\Phi$ is the standard Gaussian CDF. The expansion gives the network a wider "workspace" to compute nonlinear transformations before compressing back. The FFN output is added to its input via another residual connection and normalized.

**Step 4 — GAT Layer 2**: Identical architecture — another round of GATv2 attention + residual + LayerNorm + ELU + FFN + residual + LayerNorm, but the input and output are both 64-d (no projection needed, the residual is a direct skip). After two layers, each node's 64-d embedding encodes information from its **2-hop neighborhood** (neighbors of neighbors). In a volleyball context with k=6, this means each player's embedding is informed by nearly the entire court.

### 4.2 Temporal Encoding (across frames)

After spatial encoding, each player has a 64-d embedding at each of the 20 frames. These are stacked into a tensor of shape **[T=20, N, 64]**.

**Step 1 — Temporal positional encoding**: A **learned embedding** (not fixed sinusoidal) is added to each frame's features:

```python
z_seq = z_seq + self.temporal_pe(t_ids).unsqueeze(1)  # [T, 1, 64] broadcast to [T, N, 64]
```

The embedding table has one 64-d vector per possible frame position (up to `max_seq_len=30`). Each frame index looks up its learned vector and adds it to all players at that frame. This tells the GRU "this is frame 5 of 20" vs. "this is frame 18 of 20" — without it, the GRU would only see a sequence of graphs with no notion of which came first.

Why learned instead of fixed sinusoidal? With only 20 time steps, there are few enough positions that the model can learn optimal encodings directly. Fixed sinusoidal encodings (as in the original Transformer) are designed for very long sequences where learning is impractical.

**Step 2 — Masking before GRU**: Players not visible at frame $t$ have `mask[t, i] = False`. Their feature vectors are multiplied by zero:

```python
z_seq = z_seq * mask_seq.unsqueeze(-1).float()  # mask → [T, N, 1], zero out invisible players
```

This prevents the GRU from processing meaningless zero-initialized features as if they were real player data.

**Step 3 — Bidirectional GRU**: The tensor is reshaped to **[N, T, 64]** (batch=players, sequence=frames) and fed through the GRU:

```
Forward GRU:  frame 1 → frame 2 → ... → frame 20 → h_fwd [N, T, 128]
Backward GRU: frame 20 → frame 19 → ... → frame 1 → h_bwd [N, T, 128]
Concatenated: [N, T, 256]
Projected:    Linear(256, 128) → [N, T, 128]
Reshaped:     [T, N, 128]
```

With 2 stacked layers, the architecture is:
- Layer 1: takes the 64-d spatial embeddings, produces a 128-d sequence (per direction)
- Layer 2: takes layer 1's output, produces another 128-d sequence
- Both layers are bidirectional, so the final output is 128 (fwd) + 128 (bwd) = 256-d
- The projection layer (Linear(256, 128)) compresses this to 128-d

After the GRU, players are masked again (zeroed) to prevent any information from leaking through the GRU's recurrent connections — if a player appears at frame 10, the GRU might propagate their embedding to frames 1-9 through the backward pass. The second zeroing prevents this from affecting downstream predictions.

**Why bidirectional?** Because the model is **not autoregressive**. It doesn't predict one frame at a time. Instead, it observes a full 20-frame window, builds a representation, and then predicts all 12 future steps at once from that representation. The observation window is fully available before any prediction happens. This is analogous to the encoder in a Seq2Seq model or BERT — the encoder should see the full input, even though the decoder is causal.

With a causal GRU:
- Frame 1's embedding only knows about frame 1
- Frame 10's embedding knows about frames 1–10
- Frame 20's embedding knows about the full window

With a bidirectional GRU:
- **Every frame's embedding knows about the entire window**
- Frame 5 can see that by frame 15, two players have converged — this retroactively informs what was happening at frame 5 (the approach was starting)
- The backward pass captures "what happened after this frame" within the observation, giving the model a richer temporal context to reason from

### 4.3 Last-Frame-Only Prediction (Encoder–Decoder Pattern)

After the GRU produces embeddings for all 20 frames, the model discards frames 1–19 and **only uses frame 20** for prediction:

```python
h_last = h_seq[T - 1:T]       # [1, N, 128]
mask_last = mask_seq[T - 1:T]  # [1, N]
```

This is the **encoder–decoder pattern** used by Trajectron++ (ECCV 2020) and STGAT. The bidirectional GRU is the encoder — it reads the full observation and builds a rich representation for every frame. But predictions come only from the last frame's representation, which has been informed by the entire observation window through both the forward and backward passes.

**Why not predict from every frame?** If the model predicted from frame 10 (which is in the middle of the observation window), the backward GRU would have already processed frames 11-20 — meaning the frame-10 prediction would effectively "see" the target positions at frames 11-12. This is **data leakage**. By restricting predictions to the last frame, all target frames (21-32) are strictly in the future, beyond anything the model has observed.

### 4.4 Scene-Level Attention Pooling

After the GRU, each player has an individual 128-d embedding, but they don't yet know about the global formation. The scene attention module fixes this:

```
h_last [1, N, 128]
    │
    ├──→ Linear(128, 1) ──→ scores [1, N]
    │                          │
    │       mask out invalid players (score = -∞)
    │                          │
    │                    softmax ──→ weights [1, N]  (sum to 1)
    │                          │
    │            mask out invalid (weight = 0)
    │                          │
    └──→ einsum("tn,tnh->th", weights, h) ──→ scene_vec [1, 128]
                                                    │
                                              broadcast to [1, N, 128]
                                                    │
                              concat [h_last, scene_vec] ──→ [1, N, 256]
```

The attention scores are learned — the Linear(128, 1) layer produces a scalar importance weight for each player. Players who are more "structurally significant" (e.g., the setter in a volleyball play, or the player closest to the ball) should get higher weights.

The scene vector is a weighted average of all players' embeddings — it captures the overall formation, team movement patterns, and play state. Concatenating it with each player's individual embedding gives every player awareness of the global context, which is critical for volleyball where plays are coordinated. A libero adjusting their position makes no sense without knowing where the hitters are.

### 4.5 Trajectory Head

A 2-layer MLP takes each player's 256-d augmented embedding and outputs the trajectory:

```
256-d → Linear(256, 128) → ReLU → Dropout(0.1) → Linear(128, 24) → reshape to [12, 2]
```

The 24 output values are 12 steps × 2 coordinates (dx, dy). These are **displacement residuals** — corrections to add on top of the constant-velocity baseline. The final prediction for player $n$ at future step $h$ is:

$$\hat{\mathbf{p}}_{n, t+h} = \mathbf{p}_{n,t} + \mathbf{v}_{n,t} \cdot h + f_\theta(\cdot)_{n,h}$$

where $\mathbf{p}_{n,t}$ is the current position, $\mathbf{v}_{n,t} \cdot h$ is the CV baseline displacement, and $f_\theta(\cdot)_{n,h}$ is the learned residual from the trajectory head.

The model outputs shape **[1, N, 12, 2]** — one time step (last frame), N players, 12 horizon steps, 2 coordinates. The `TemporalGNNSequenceModel` is a thin wrapper class that just calls `self.model(frames_data)` — it exists for compatibility with the training code interface.

---

## 5. Training (`sportsmot/train.py` — `train_step`)

### 5.1 Loss Function

The model's output is `pred_residual` of shape [1, N, 12, 2]. The predicted trajectory is:

```
pred_traj = CV_baseline[last_frame] + pred_residual
```

The loss is **Smooth L1** (Huber loss) between the predicted trajectory and the ground truth trajectory, using only the **last frame's** targets:

```python
err = SmoothL1(pred_traj, y_lf, reduction="none")  # [1, N, H, 2]
err = err.mean(dim=-1)                               # [1, N, H] — average dx and dy
```

Smooth L1 is quadratic for small errors (like MSE, providing a smooth gradient landscape near the optimum) and linear for large errors (like L1, preventing outliers from generating explosive gradients). See Section 0.9 for the formula.

**Horizon weighting**: The error at each step is multiplied by a linearly increasing weight:

```python
horizon_w = torch.linspace(1.0, 2.0, H)  # [1.0, 1.09, 1.18, ..., 2.0]
err = err * horizon_w                     # later steps get up to 2× the weight
```

Rationale: the CV baseline is most accurate at step 1 (0.04s ahead — velocity barely changes in one frame) and least accurate at step 12 (0.48s ahead — players have time to change direction). The GNN adds the most value at later steps, so the loss emphasizes them. A uniform weighting would let the model optimize primarily for the easy short-term steps while underweighting the harder long-term predictions.

Only valid entries (where `target_mask[last_frame]` is True) contribute to the loss. The mask filters out players who disappear before the target frame.

### 5.2 Optimization

**Adam optimizer** with learning rate 5e-4. Adam adapts the learning rate per-parameter using running averages of the gradient and squared gradient. This is standard for training neural networks.

**Decoupled weight decay** (1e-4): The code separates parameters into two groups:
- **Weight matrices** (ndim > 1, not containing "bias" or "ln" in the name): These get L2 regularization (weight_decay=1e-4). This penalizes large weights, acting as a regularizer that prevents overfitting by discouraging overly complex functions.
- **Biases, LayerNorm scale/shift** (ndim ≤ 1, or name contains "bias"/"ln"): These get **no** weight decay (weight_decay=0). Why? LayerNorm has two learned parameters per feature: a scale $\gamma$ and shift $\beta$. Applying L2 penalty would push $\gamma$ toward zero, counteracting the normalization. Biases are already constrained by the network structure and don't benefit from regularization.

```python
# From main.py:
if param.ndim <= 1 or "bias" in name or "ln" in name:
    no_decay_params.append(param)
else:
    decay_params.append(param)
```

**Learning rate schedule**: Two phases combined with `SequentialLR`:

1. **Linear warmup** (epochs 1–3): LR ramps from 0.05e-4 (= 5e-6) to 5e-4. Starting with a tiny LR prevents early training from making wild, uninformed updates that could push the model into a bad region of parameter space. By epoch 3, the model has learned enough structure that a higher LR is safe.

2. **Cosine annealing** (epochs 4–30): LR follows a half-cosine from 5e-4 down to 1e-5:

$$\text{lr}_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{t}{T_{\max}}\pi\right)\right)$$

This provides a smooth decay that slows down as training progresses, giving the model more time to fine-tune near the end.

**Gradient clipping** (`clip_grad_norm_(model.parameters(), 1.0)`): If the total gradient norm exceeds 1.0, all gradients are scaled down proportionally. This prevents **gradient explosions** — occasional training windows where the attention mechanism concentrates on few neighbors, producing extremely large gradients that would otherwise destabilize the model. The norm-based clipping preserves the direction of the gradient while limiting its magnitude.

### 5.3 Training Loop

Each epoch:
1. For each of the 8 training sequences, enumerate all valid starting frames (where `start + seq_window + horizon ≤ max_frame`). Then **randomly sample** 20 of them (using the seeded RNG for reproducibility). This gives ~160 training windows per epoch.
2. All windows across all sequences are **shuffled** together, so the model doesn't process one full sequence at a time. Without shuffling, the model would adapt to sequence-specific patterns and then immediately overwrite them when switching to the next sequence.
3. For each window: build the temporal batch (with augmentation), move tensors to GPU, forward pass, compute loss on the last frame only, backpropagate, clip gradients, optimizer step.
4. Each window is a single gradient update (no mini-batch accumulation). This means ~160 weight updates per epoch.

Progress is logged every 20 windows: `[train] window 41/160`.

---

## 6. Evaluation (`sportsmot/train.py` — `evaluate_window`)

### 6.1 Metrics

After each epoch, the model is evaluated on 6 validation sequences (no augmentation, no gradients). The model's residual output is added to the CV baseline to produce the full predicted trajectory, then compared against ground truth — all using only the **last frame** of each window.

| Metric | What It Measures |
|--------|-----------------|
| **ADE** | Average Displacement Error — mean L2 error (in court meters) across all valid (player, step) pairs from the last frame. Lower is better. |
| **ADE @h1** | ADE at step 1 only (0.04s ahead) — easiest horizon. Shows how well the model captures immediate dynamics. |
| **ADE @h6** | ADE at step 6 only (0.24s ahead) — medium horizon. |
| **ADE @hmax** | ADE at step 12 only (0.48s ahead) — hardest horizon. Shows how well the model predicts longer-term behavior changes. |
| **FDE** | Final Displacement Error — L2 error at step 12 only. Unlike ADE@hmax which averages across players, FDE is the standard trajectory-prediction metric: how far off is the prediction at the end of the prediction horizon? |
| **CV ADE** | What the constant-velocity baseline achieves — the bar the model must beat. If the model's ADE > CV ADE, it's worse than just assuming everyone keeps moving straight. |
| **CV FDE** | CV baseline's FDE — same idea for the final step. |
| **Validation loss** | Same Smooth L1 + horizon-weighted loss as training, computed without backprop — used to detect overfitting (val loss rising while train loss drops). |
| **Beat CV rate** | Fraction of individual (player, step) predictions where the model's error is smaller than CV's error. A value of 0.6 means the model is better than CV for 60% of all predictions. |
| **Beat CV FDE rate** | Fraction of players where the model's FDE is smaller than CV's FDE. This is more meaningful than Beat CV rate because it focuses on the hardest, most impactful predictions. |
| **Delta gain** | CV_ADE − model_ADE — positive means the model beats CV. Measures the absolute improvement in meters. |
| **Mean residual norm** | Average L2 magnitude of the learned residual across all valid predictions. If near zero, the model is essentially trusting CV and not making corrections. If very large, the model is making aggressive corrections (possibly overfitting). |

### 6.2 Model Selection

The model with the **lowest validation FDE** is saved as `results/best_model.pt`. FDE is chosen because it's the most "honest" single metric — it measures accuracy at the hardest prediction point (furthest into the future), where the GNN's spatial reasoning matters most and the CV baseline is weakest.

If FDE doesn't improve for 7 consecutive epochs, training stops early (`early_stop_patience=7`). This prevents wasting compute on a model that has converged, and provides implicit regularization — stopping before the model has time to overfit to training data.

### 6.3 Validation Loss vs. Metrics

The validation loss (`compute_val_loss`) uses the exact same Smooth L1 + horizon weighting as training, just without backpropagation. It's useful for detecting overfitting:
- **Training loss drops, val loss drops** → model is learning generalizable patterns (good)
- **Training loss drops, val loss rises** → model is memorizing training data (overfitting)
- **Both plateau** → model has converged

The validation loss is computed separately from the metrics because the loss includes horizon weighting and Smooth L1's nonlinear error function, while ADE/FDE use raw L2 distance. They measure related but distinct things.

---

## 7. Main Entrypoint (`main.py`)

The `Config` dataclass holds all hyperparameters in one place:

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `seq_window` | 20 | Number of frames the model observes (0.8s at 25fps) |
| `horizon` | 12 | Number of future steps to predict (0.48s) |
| `k_neighbors` | 6 | Edges per player in the kNN graph |
| `gat_hidden_dim` | 64 | Output dimension of each GAT layer |
| `gat_heads` | 4 | Number of parallel attention heads |
| `gru_hidden_dim` | 128 | Hidden state size of each GRU direction |
| `dropout` | 0.1 | Dropout rate throughout the model |
| `cnn_proj_dim` | 128 | DINOv2 projection output dimension |
| `epochs` | 30 | Maximum training epochs |
| `lr` | 5e-4 | Peak learning rate |
| `weight_decay` | 1e-4 | L2 regularization for weight matrices |
| `train_windows_per_seq` | 20 | Windows sampled per sequence per epoch |
| `val_windows_per_seq` | 20 | Maximum val windows per sequence |
| `eval_stride` | 8 | Frame stride for enumerating val windows |
| `grad_clip_norm` | 1.0 | Maximum gradient norm |
| `early_stop_patience` | 7 | Epochs without improvement before stopping |
| `max_train_sequences` | 8 | How many of the 45 train sequences to load |
| `max_val_sequences` | 6 | How many of the 45 val sequences to load |

The `main()` function orchestrates the full pipeline:

1. **Load splits**: Reads sequence names from `splits_txt/train.txt` and `splits_txt/val.txt`. These files list one sequence name per line. If the files don't exist, it falls back to scanning the dataset directory.

2. **Load datasets**: Creates `MOTDataset` objects for up to 8 train and 6 val sequences. Each loads its tracks and initializes the CNN backbone.

3. **Pre-extract CNN embeddings**: Before training begins, all DINOv2 embeddings are extracted in batched mode. This is a one-time cost (~2–5 minutes) that makes training much faster because individual crop extractions during training would be the bottleneck.

4. **Determine feature dimensions**: The code probes the first training sequence by building one temporal batch and checking the actual `edge_attr` shape. This avoids hardcoding the edge feature dimension (which would break if CNN is disabled, changing it from 12 to 11).

5. **Create model**: Instantiates `PlayerSpatiotemporalGNN` inside `TemporalGNNSequenceModel`, moves to GPU.

6. **Create optimizer and scheduler**: Adam with decoupled weight decay, linear warmup → cosine annealing.

7. **Training loop** (up to 30 epochs): Each epoch shuffles training windows, processes them with backpropagation, then evaluates on validation. Best model saved by FDE.

8. **Final evaluation**: After training (or early stopping), loads the best checkpoint and runs a final evaluation on all validation windows, printing the complete metric table.

### 7.1 Window Sampling

**Training** (`_sample_train_starts`): For each sequence, all valid starting frames are enumerated (stride=1, meaning every possible starting position). Then 20 are **randomly sampled** without replacement using the seeded RNG. Every epoch gets different random windows — this means the model never sees the exact same training window twice (with high probability), acting as a form of data augmentation on top of the geometric augmentations.

**Validation** (`_spread_starts`): Starting frames are enumerated with stride=8 (every 8th frame, to reduce overlap between adjacent windows). Then up to 20 are chosen at **uniform intervals** across the full range: if there are 100 candidate starts and we want 20, we take starts at positions 0, 5, 10, 15, ..., 95. This gives **deterministic, reproducible** evaluation — the same validation windows every epoch, so metric changes reflect model improvement, not sampling noise.

---

## 8. Data Splits

The project uses the SportsMOT volleyball subset:

| Split | Sequences | Source Videos |
|-------|-----------|---------------|
| Train | 45 | 12 |
| Val | 45 | 13 |
| Test | 150 | 24 |

There is **zero overlap** between splits at both the sequence and video level — no train video appears in val or test. This prevents data leakage.

---

## 9. The Full Pipeline, End to End

```
Video frames + MOT tracking data (bounding boxes per frame)
        │
        ▼
   ┌─────────────────────────────────────────────────────────┐
   │  data.py  — Sequence Loading                            │
   │    Parse gt.txt → tracks[trackID][frameID] → {x,y,w,h} │
   │    Load homography → pixel-to-court-meter transform     │
   │    Load DINOv2 ViT-S/14 (frozen, singleton)             │
   │    Pre-extract all CNN embeddings (batched, cached)      │
   └──────────────────────┬──────────────────────────────────┘
                          │
                          ▼
   ┌─────────────────────────────────────────────────────────┐
   │  train.py  — Batch Construction  (per 20-frame window)  │
   │                                                          │
   │  For each of 20 frames:                                  │
   │    • Compute positions (center of bbox → homography)     │
   │    • Compute velocity (3-frame smoothed average)         │
   │    • Compute acceleration (2nd-order finite difference)  │
   │    • Look up cached DINOv2 embedding (L2-normalized)     │
   │    • Normalize scalars (÷ pos_scale, ÷ vel_scale)        │
   │    • Concatenate: [CNN_384d | cx cy vx vy spd ax ay w h vis] = 394-d │
   │    • Build kNN graph (k=6 + self-loops) from positions   │
   │    • Compute 12 edge features (spatial + temporal delta) │
   │    • Normalize edge features (÷ pos_scale where needed)  │
   │                                                          │
   │  Across window:                                          │
   │    • Compute labels: true displacement at t+1..t+12      │
   │    • Compute CV baseline: velocity × step                │
   │    • Apply augmentation (rotation ±30°, flip 50%, scale) │
   │    • Track prev_positions for temporal delta features     │
   └──────────────────────┬──────────────────────────────────┘
                          │
                          ▼
   ┌──────────────────────────────────────────────────────────┐
   │  model.py  — Forward Pass                                │
   │                                                           │
   │  SPATIAL ENCODING (per frame, independently):             │
   │    CNN proj: 384→256→128 (MLP with ReLU+Dropout)         │
   │    Concat with 10 scalars → 138-d node feature            │
   │    Edge MLP: 12-d + residual(12→48→12) → learned edges    │
   │    GATv2 Block 1: GAT(138→64, 4 heads) + residual(proj)  │
   │                   → LayerNorm → ELU → Dropout             │
   │                   → FFN(64→256→64, GELU) + residual       │
   │                   → LayerNorm → 64-d                      │
   │    GATv2 Block 2: GAT(64→64, 4 heads) + residual(skip)   │
   │                   → LayerNorm → ELU                       │
   │                   → FFN(64→256→64, GELU) + residual       │
   │                   → LayerNorm → 64-d per player           │
   │                                                           │
   │  TEMPORAL ENCODING (across 20 frames):                    │
   │    Stack → [20, N, 64]                                    │
   │    + Learned temporal positional encoding                 │
   │    Zero-mask invisible players                            │
   │    Reshape → [N, 20, 64]                                  │
   │    Bidirectional GRU (2-layer, 128-d per direction)        │
   │      → [N, 20, 256] → Linear(256→128)                    │
   │    Reshape → [20, N, 128]                                 │
   │    Zero-mask invisible players again                      │
   │                                                           │
   │  LAST-FRAME EXTRACTION:                                   │
   │    Take frame 20 only → [1, N, 128]                       │
   │                                                           │
   │  SCENE ATTENTION POOLING:                                 │
   │    Attention scores → softmax → weighted sum → scene vec  │
   │    Concat [player_128d, scene_128d] → 256-d               │
   │                                                           │
   │  TRAJECTORY HEAD:                                         │
   │    MLP(256→128→24) → reshape [1, N, 12, 2]               │
   │    = (dx, dy) residual at each of 12 future steps         │
   └────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
   Final prediction = CV baseline + learned residual
   Loss = Smooth L1(prediction, ground truth), horizon-weighted [1.0→2.0]
   Optimizer step with gradient clipping
```

---

## 10. Key Design Decisions

1. **Residual over CV**: Instead of predicting absolute displacement, the model predicts corrections to the CV baseline. This is easier to learn — the model only needs to capture what CV gets wrong (direction changes, stops, interactions). If the GNN learns nothing useful, the residual converges to zero and the prediction falls back to CV automatically. This also gives the loss function a better signal — a small improvement over CV is directly visible as a smaller residual error, rather than being hidden inside a large absolute displacement.

2. **Multi-step output (non-autoregressive)**: The model predicts all 12 future steps at once rather than autoregressively (predicting step 1, then using that to predict step 2, etc.). Autoregressive approaches suffer from **error accumulation** — a small error at step 1 feeds into step 2's input, causing a larger error, which feeds into step 3, etc. By predicting all steps simultaneously from the same encoded representation, each step's error is independent.

3. **Horizon weighting**: Later steps get higher loss weight (linearly from 1.0 to 2.0) because that's where CV is least accurate and where the GNN adds the most value. Without weighting, the model would disproportionately optimize for the easy short-term steps (where CV is already good) and underweight the valuable long-term corrections.

4. **Scene attention**: Individual player predictions benefit from knowing the whole formation — in volleyball, plays are coordinated, so one player's movement signals what others will do. A setter's position tells the model where the spike will come from; the blockers' positions tell the model where the defense is forming. The attention weights are learned, so the model discovers which players are "structurally important" for predicting the scene's evolution.

5. **Frozen visual backbone**: DINOv2 is a 21M-parameter pre-trained model. Freezing it serves three purposes: (a) saves GPU memory (no gradient storage for 21M params), (b) prevents **catastrophic forgetting** (fine-tuning on ~160 windows/epoch would overwrite the rich visual knowledge learned from millions of images), and (c) the small trainable projection (384→256→128) is sufficient to extract task-relevant information from the fixed representations.

6. **Homography projection**: Working in court meters rather than pixels makes the problem well-posed — the model predicts physical distances, not pixel distances that depend on camera angle and zoom. A 1-meter displacement is 1 meter regardless of where on the court it happens. Without homography, a player near the camera baseline appears to move 50 pixels while one near the far endline moves 10 pixels for the same 1-meter displacement, confusing the model.

7. **Last-frame-only prediction**: By only predicting from the final observation frame, the model prevents data leakage through the backward GRU. If predictions were made from frame 10, the backward GRU at frame 10 would have already seen frames 11-20, which overlap with the prediction targets. This encoder-decoder separation is standard in trajectory prediction literature (Trajectron++, STGAT).

8. **k=6 neighbors**: With 12 players on a volleyball court (6 per team), k=6 means each player connects to roughly half the court, including players from both teams. Two GAT layers extend this to the 2-hop neighborhood, effectively giving each player access to the entire court. Larger k would add mostly redundant edges (and computational cost), while smaller k would miss important interactions.

9. **GATv2 over GAT**: GATv2's dynamic attention (where the relevance of neighbor B depends on the query from A) is strictly more expressive than GAT's static ranking. In volleyball, the same opposing player might be highly relevant when blocking but irrelevant when the ball is on the other side. GATv2 can capture this context-dependency.

10. **Edge features with temporal deltas**: Instead of forcing the GRU to infer whether players are converging or diverging from sequences of static distance snapshots, the model receives these derivatives as explicit input features. This reduces what the temporal model needs to learn and provides a direct signal for interaction dynamics.

---

## 11. What Caused the Accuracy Jump

The model went through several iterations before reaching its current performance level. The two changes that produced the largest single improvement were the **bidirectional GRU** and **temporal edge features**, both inspired by the paper "Dynamic graph neural networks for UAV-based group activity recognition in structured team sports" (Zahra et al., 2025). Here's why each one mattered so much:

### 11.1 Bidirectional GRU (the bigger factor)

The original model used a **causal (unidirectional) GRU** — when encoding frame 5, it could only see frames 1–5. This seems intuitively correct for prediction ("don't look at the future"), but it's actually suboptimal for this architecture.

The key insight is that the model is **not autoregressive**. It doesn't predict one frame at a time. Instead, it observes a full 20-frame window, builds a representation, and then predicts all 12 future steps at once from that representation. The observation window is fully available before any prediction happens. This is analogous to the encoder in a Seq2Seq model or BERT — the encoder should see the full input, even though the decoder is causal.

With a causal GRU:
- Frame 1's embedding only knows about frame 1
- Frame 10's embedding knows about frames 1–10
- Frame 20's embedding knows about the full window

With a **bidirectional GRU**:
- **Every frame's embedding knows about the entire window**
- Frame 5 can see that by frame 15, two players have converged — this retroactively informs what was happening at frame 5 (the approach was starting)
- The backward pass captures "what happened after this frame" within the observation, giving the model a richer temporal context to reason from

In volleyball specifically, plays develop over the full observation window. A setter approaching the net at frame 5 only makes sense in context of the spike at frame 18. The causal GRU at frame 5 couldn't see the spike coming, so its embedding was impoverished. The bidirectional GRU gives frame 5 the full context of the developing play.

The forward and backward hidden states (128-d each) are concatenated to 256-d and projected back to 128-d via a learned linear layer, preserving the downstream architecture.

**Important**: This is NOT "cheating" by looking at future data. The bidirectional GRU only sees the **observation window** (frames 1–20). The prediction targets (frames 21–32) are never fed to the model. The backward pass helps the model build a richer representation of the observed past, not peek at the future.

### 11.2 Temporal Edge Features (the supporting factor)

The original edge features were computed independently at each frame — the model could see that two players are 3 meters apart, but not whether that distance was **increasing or decreasing**. This forced the GRU to implicitly learn convergence/divergence patterns from sequences of static snapshots.

Two new temporal edge features make this explicit:
- **Delta distance**: `dist_t - dist_{t-1}` — negative means players are converging, positive means diverging
- **Delta heading**: change in relative bearing between two players from the previous frame, wrapped to [-1, 1]

These directly encode the **derivative of the spatial relationship graph**, which is exactly the signal needed for trajectory prediction. Instead of the model spending capacity learning "if distance was 5m at t-1 and 4m at t, they're converging," it gets that information as a raw feature.

### 11.3 Why These Two Changes Compound

The bidirectional GRU and temporal edge features reinforce each other:

1. **Temporal edges give the GRU better input** — each frame's graph now explicitly encodes how the spatial relationships are evolving, not just their current state. The GRU doesn't have to discover temporal dynamics from static snapshots.

2. **Bidirectional GRU gives temporal edges full context** — the delta features say "these players are converging right now." The backward GRU pass tells the model what happened *after* that convergence (a block, a set, a spike). This lets the model learn patterns like "convergence followed by rapid separation → jump/spike."

3. **Parameter increase helps** — the changes increased the model from ~321K to ~836K parameters (mainly the bidirectional GRU and the wider edge MLP). The original model may have been underparameterized for the complexity of volleyball dynamics. The additional capacity is used effectively because it's targeted at temporal reasoning, which is exactly where CV baselines fall short.

### 11.4 What Didn't Change

These factors stayed constant across the jump:
- CNN backbone (DINOv2 ViT-S/14, frozen)
- Spatial encoder (2× GATv2 with residual + FFN)
- Scene attention pooling
- Loss function (Smooth L1, horizon-weighted)
- Training schedule (Adam, warmup + cosine, grad clip)
- Data augmentation (rotation, flip, scale)
- Data splits and evaluation protocol

This confirms the improvement came specifically from better temporal modeling, not from hyperparameter tuning or data changes.

---

## 12. Training Results

The model was trained on 8 sequences (of 45 available) and validated on 6. Best performance was reached at epoch 8 (early stopping triggered at epoch 15):

| Metric | Value |
|--------|-------|
| **ADE** | 0.267 meters |
| **FDE** | 0.488 meters |
| **CV ADE** | 0.323 meters |
| **CV FDE** | 0.624 meters |
| **Beat CV rate** | 60.0% |
| **Beat CV FDE rate** | 65.8% |

**Interpretation**: The model reduces ADE by 17% relative to the CV baseline (0.323 → 0.267) and FDE by 22% (0.624 → 0.488). It beats CV for 60% of all individual (player, step) predictions and for 66% of final-step predictions. The improvement is larger at later horizons (where CV is weakest), confirming that the GNN is learning meaningful interaction-based corrections.

The model has 835,861 trainable parameters. Training takes approximately 10-15 minutes per epoch on an RTX 4070 SUPER (12GB VRAM).

---

## 13. Glossary

| Term | Definition |
|------|-----------|
| **ADE** | Average Displacement Error — mean L2 distance between predicted and true positions, averaged across all players and time steps |
| **Attention** | A mechanism where the model learns to assign different importance weights to different inputs |
| **Backpropagation** | The algorithm for computing how each weight contributed to the loss, enabling gradient-based learning |
| **Bidirectional** | Processing a sequence in both forward and backward directions to give each position context from the entire sequence |
| **Bounding box** | A rectangle (x, y, width, height) around a detected player in a video frame |
| **Class token** | In a Vision Transformer, a special token whose output summarizes the entire image |
| **Constant Velocity (CV)** | The baseline prediction: assume the player continues at their current speed and direction |
| **Cosine annealing** | A learning rate schedule that follows a half-cosine curve from a peak to a minimum |
| **CVAE** | Conditional Variational Autoencoder — a probabilistic model that can generate multiple plausible outputs |
| **DINOv2** | A self-supervised vision model by Meta that learns visual representations without labels |
| **Dropout** | During training, randomly zeroing out a fraction of activations to prevent overfitting |
| **Edge** | A connection between two nodes in a graph |
| **Encoder-decoder** | Architecture pattern where an encoder reads the full input and a decoder produces output from the encoded representation |
| **FDE** | Final Displacement Error — L2 error at the last predicted time step only |
| **FFN** | Feed-Forward Network — a two-layer MLP with expansion and compression, standard in Transformers |
| **GAT** | Graph Attention Network — a GNN that uses attention to weight neighbor contributions |
| **GATv2** | An improved version of GAT with dynamic (query-dependent) attention scores |
| **GELU** | Gaussian Error Linear Unit — a smooth activation function used in modern Transformers |
| **GNN** | Graph Neural Network — a neural network that operates on graph-structured data |
| **Gradient clipping** | Limiting the magnitude of gradients during backpropagation to prevent training instability |
| **GRU** | Gated Recurrent Unit — a type of recurrent neural network with update and reset gates |
| **Homography** | A 3×3 matrix that maps 2D points between two planes (here: image pixels → court meters) |
| **Horizon** | The number of future time steps to predict |
| **kNN** | k-Nearest Neighbors — connecting each node to its k closest nodes by distance |
| **L2 norm** | The Euclidean distance (square root of sum of squared components) |
| **LayerNorm** | Layer Normalization — normalizing activations across features to stabilize training |
| **Message passing** | The core GNN operation: each node collects and aggregates information from its neighbors |
| **MOT** | Multi-Object Tracking — a computer vision task that tracks multiple objects across video frames |
| **Node** | A vertex in a graph — here, a player on the court |
| **Residual connection** | Adding a layer's input to its output ($f(x) + x$), enabling gradient flow in deep networks |
| **Residual prediction** | Predicting the correction to a baseline rather than the full output |
| **Self-loop** | An edge from a node to itself, allowing a node to "attend to" its own features |
| **Smooth L1** | A loss function that's quadratic for small errors and linear for large ones (robust to outliers) |
| **Softmax** | A function that converts a vector of scores into a probability distribution (all positive, sum to 1) |
| **Temporal** | Relating to time — here, across frames in a video |
| **ViT** | Vision Transformer — a Transformer architecture applied to image patches |
| **Weight decay** | L2 regularization — penalizing large weights to prevent overfitting |
