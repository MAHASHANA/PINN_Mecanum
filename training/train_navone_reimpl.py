#!/usr/bin/env python3
"""
Reimplementation of Navone et al. (2023) - "Online Learning of Wheel Odometry Correction"
Architecture: 2D CNN + Squeeze-and-Excitation attention blocks (REMNet-inspired)

Adapted for mecanum/omnidirectional robots:
- Input: 9 channels (cmd_vx, cmd_vy, cmd_vyaw, wheel_vx, wheel_vy, wheel_vyaw, imu_gz, imu_ax, imu_ay)
- Output: 3 (delta_x, delta_y, delta_yaw)
- Training: batch learning on pre-collected bags (not online)

Paper reference: arXiv:2303.11725v1
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import json
import time

# ============================================================
# Hyperparameters (from paper Section 3.1)
# ============================================================
T = 10          # temporal window size (number of past timesteps)
C_IN = 9        # input channels (our mecanum robot has 9 vs their 8)
F_FILTERS = 64  # number of convolutional filters
N_RRM = 2       # number of Residual Reduction Modules
R_RATIO = 4     # SE bottleneck ratio
K_SIZE = 3      # kernel size for all convolutions
DROPOUT = 0.1   # dropout rate

BATCH_SIZE = 32
LR = 1e-4       # learning rate for batch learning (paper: 1e-4)
EPOCHS = 300
OUTPUT_DIR = Path("/home/lucid25/ai-agent/lerobot/outputs/navone_reimpl")

TRAIN_NPZ = Path("/home/lucid25/ai-agent/lerobot/data/training_npz/lavobot_physical_ai_001.npz")
TEST_NPZ = Path("/home/lucid25/ai-agent/lerobot/data/test_npz/lavobot_test_014.npz")


# ============================================================
# Squeeze-and-Excitation Block (Section 2.2)
# ============================================================
class SqueezeExciteBlock(nn.Module):
    """
    Channel attention mechanism.

    1. Squeeze: Global Average Pooling over T and C dims -> (batch, F)
    2. Excite: Dense(F -> F/R) -> ReLU -> Dense(F/R -> F) -> Sigmoid
    3. Multiply weights with input features

    This learns "which feature channels matter right now" and re-weights them.
    """
    def __init__(self, n_filters, ratio=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # pools over T and C dims
        self.fc = nn.Sequential(
            nn.Linear(n_filters, n_filters // ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(n_filters // ratio, n_filters, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape: (batch, F, T, C)
        b, f, _, _ = x.shape
        # Squeeze: average over spatial dims
        y = self.avg_pool(x).view(b, f)  # (batch, F)
        # Excite: learn channel weights
        y = self.fc(y).view(b, f, 1, 1)  # (batch, F, 1, 1)
        # Scale: re-weight channels
        return x * y


# ============================================================
# Residual Block (Conv2D + SE attention)
# ============================================================
class ResidualBlock(nn.Module):
    """
    Conv2D(K x 1) -> BatchNorm -> ReLU -> SE Block
    With residual connection: output = input + SE(conv(input))
    """
    def __init__(self, n_filters, kernel_size, ratio):
        super().__init__()
        # Conv on temporal dimension only (kernel K x 1)
        self.conv = nn.Conv2d(
            n_filters, n_filters,
            kernel_size=(kernel_size, 1),
            padding=(kernel_size // 2, 0),  # same padding on T dim
            bias=False
        )
        self.bn = nn.BatchNorm2d(n_filters)
        self.se = SqueezeExciteBlock(n_filters, ratio)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn(self.conv(x)))
        out = self.se(out)
        return out + residual  # residual connection


# ============================================================
# Reduction Block (halves temporal dimension)
# ============================================================
class ReductionBlock(nn.Module):
    """
    Two parallel conv branches with stride=2 on T dimension:
    - Branch 1: Conv2D(K x 1, stride=2) - captures local patterns
    - Branch 2: Conv2D(1 x 1, stride=2) - pointwise features
    Output = sum of both branches (T is halved)
    """
    def __init__(self, n_filters, kernel_size):
        super().__init__()
        self.branch_local = nn.Conv2d(
            n_filters, n_filters,
            kernel_size=(kernel_size, 1),
            stride=(2, 1),
            padding=(kernel_size // 2, 0),
            bias=False
        )
        self.branch_point = nn.Conv2d(
            n_filters, n_filters,
            kernel_size=(1, 1),
            stride=(2, 1),
            bias=False
        )
        self.bn = nn.BatchNorm2d(n_filters)

    def forward(self, x):
        out = self.branch_local(x) + self.branch_point(x)
        return F.relu(self.bn(out))


# ============================================================
# Residual Reduction Module (RRM) = Residual + Reduction
# ============================================================
class ResidualReductionModule(nn.Module):
    def __init__(self, n_filters, kernel_size, ratio):
        super().__init__()
        self.res = ResidualBlock(n_filters, kernel_size, ratio)
        self.red = ReductionBlock(n_filters, kernel_size)

    def forward(self, x):
        return self.red(self.res(x))


# ============================================================
# Full Navone Architecture
# ============================================================
class NavoneOdomCorrector(nn.Module):
    """
    Full architecture from Figure 2 of the paper:

    Input (T, C, 1)
      -> Conv2D(K,1) with F filters -> (T, C, F)
      -> N x RRM blocks -> (T/2^N, C, F)
      -> Flatten
      -> Dense -> Dropout -> Dense(3)
      -> Output: (delta_x, delta_y, delta_theta)
    """
    def __init__(self, temporal_steps=10, n_channels=9, n_filters=64,
                 n_rrm=2, ratio=4, kernel_size=3, dropout=0.1):
        super().__init__()

        self.temporal_steps = temporal_steps
        self.n_channels = n_channels

        # Initial convolution: (batch, 1, T, C) -> (batch, F, T, C)
        self.backbone_conv = nn.Sequential(
            nn.Conv2d(1, n_filters, kernel_size=(kernel_size, 1),
                      padding=(kernel_size // 2, 0), bias=False),
            nn.BatchNorm2d(n_filters),
            nn.ReLU(inplace=True)
        )

        # Stack of N Residual Reduction Modules
        self.rrm_blocks = nn.Sequential(*[
            ResidualReductionModule(n_filters, kernel_size, ratio)
            for _ in range(n_rrm)
        ])

        # Calculate flattened size after RRMs
        # T gets halved N times: T_out = T // (2^N)
        t_out = temporal_steps
        for _ in range(n_rrm):
            t_out = (t_out + 1) // 2  # ceiling division for stride=2 with padding

        flat_size = t_out * n_channels * n_filters

        # Output head
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 3)  # delta_x, delta_y, delta_theta
        )

        # Print architecture info
        total_params = sum(p.numel() for p in self.parameters())
        print(f"NavoneOdomCorrector: {total_params:,} parameters")
        print(f"  Input: ({temporal_steps}, {n_channels})")
        print(f"  Filters: {n_filters}, RRM blocks: {n_rrm}, SE ratio: {ratio}")
        print(f"  T after RRMs: {t_out}, flat size: {flat_size}")

    def forward(self, x):
        # x shape: (batch, T, C) - temporal window of sensor readings
        # Reshape to (batch, 1, T, C) for 2D convolutions
        x = x.unsqueeze(1)

        # Backbone conv
        x = self.backbone_conv(x)  # (batch, F, T, C)

        # RRM blocks
        x = self.rrm_blocks(x)  # (batch, F, T/2^N, C)

        # Output head
        x = self.head(x)  # (batch, 3)

        return x


# ============================================================
# Dataset: creates temporal windows from .npz data
# ============================================================
class OdomCorrectionDataset(Dataset):
    """
    Creates (input, target) pairs from the .npz data.

    Input: window of T consecutive observations (T, C)
           = last T timesteps of sensor readings
    Target: the action (delta_pose) at the last timestep of the window

    Respects episode boundaries — no windows span across episodes.
    """
    def __init__(self, npz_path, temporal_steps=10, normalize=True):
        data = np.load(npz_path, allow_pickle=True)
        self.observations = data['observations'].astype(np.float32)  # (N, 9)
        self.actions = data['actions'].astype(np.float32)            # (N-1, 3)
        self.episode_starts = data['episode_starts']
        self.episode_ends = data['episode_ends']
        self.T = temporal_steps

        # Build valid indices: each index i means we use observations[i-T+1:i+1]
        # and predict actions[i] (the action at timestep i)
        self.valid_indices = []
        for ep_start, ep_end in zip(self.episode_starts, self.episode_ends):
            # Need at least T observations and 1 action within episode
            # actions[i] exists for i in [ep_start, ep_end-1] (since actions has 1 fewer element)
            start_idx = ep_start + self.T - 1  # earliest index with T observations
            end_idx = min(ep_end, len(self.actions) - 1)  # latest valid action index
            for i in range(start_idx, end_idx + 1):
                self.valid_indices.append(i)

        self.valid_indices = np.array(self.valid_indices)

        # Compute normalization stats from observations and actions
        self.obs_mean = self.observations.mean(axis=0)
        self.obs_std = self.observations.std(axis=0) + 1e-8
        self.act_mean = self.actions.mean(axis=0)
        self.act_std = self.actions.std(axis=0) + 1e-8

        self.normalize = normalize

        print(f"Dataset: {npz_path.name}")
        print(f"  {len(self.valid_indices)} valid windows (T={self.T})")
        print(f"  {len(self.episode_starts)} episodes")
        print(f"  Obs stats: mean={self.obs_mean}, std={self.obs_std}")
        print(f"  Act stats: mean={self.act_mean}, std={self.act_std}")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        i = self.valid_indices[idx]

        # Extract temporal window of observations
        obs_window = self.observations[i - self.T + 1: i + 1].copy()  # (T, C)
        action = self.actions[i].copy()  # (3,)

        # Normalize
        if self.normalize:
            obs_window = (obs_window - self.obs_mean) / self.obs_std
            action = (action - self.act_mean) / self.act_std

        return torch.from_numpy(obs_window), torch.from_numpy(action)


# ============================================================
# Training Loop
# ============================================================
def train():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load datasets
    print("\n=== Loading Data ===")
    train_dataset = OdomCorrectionDataset(TRAIN_NPZ, temporal_steps=T)
    test_dataset = OdomCorrectionDataset(TEST_NPZ, temporal_steps=T, normalize=True)

    # Use training stats for test normalization (critical!)
    test_dataset.obs_mean = train_dataset.obs_mean
    test_dataset.obs_std = train_dataset.obs_std
    test_dataset.act_mean = train_dataset.act_mean
    test_dataset.act_std = train_dataset.act_std

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0)

    # Create model
    print("\n=== Model ===")
    model = NavoneOdomCorrector(
        temporal_steps=T,
        n_channels=C_IN,
        n_filters=F_FILTERS,
        n_rrm=N_RRM,
        ratio=R_RATIO,
        kernel_size=K_SIZE,
        dropout=DROPOUT
    ).to(device)

    # Loss: MAE (Mean Absolute Error) as specified in paper Section 2.3
    criterion = nn.L1Loss()

    # Optimizer: Adam as specified in paper Section 3.1
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.999), eps=1e-8)

    # Learning rate scheduler (not in paper, but helps convergence)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    # Save normalization stats
    stats = {
        'obs_mean': train_dataset.obs_mean.tolist(),
        'obs_std': train_dataset.obs_std.tolist(),
        'act_mean': train_dataset.act_mean.tolist(),
        'act_std': train_dataset.act_std.tolist(),
    }
    with open(OUTPUT_DIR / 'norm_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)

    # Training
    print(f"\n=== Training ({EPOCHS} epochs) ===")
    best_test_loss = float('inf')
    train_losses = []
    test_losses = []

    for epoch in range(1, EPOCHS + 1):
        # --- Train ---
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for obs_batch, act_batch in train_loader:
            obs_batch = obs_batch.to(device)  # (B, T, C)
            act_batch = act_batch.to(device)  # (B, 3)

            optimizer.zero_grad()
            pred = model(obs_batch)  # (B, 3)
            loss = criterion(pred, act_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        train_loss = epoch_loss / n_batches
        train_losses.append(train_loss)
        scheduler.step()

        # --- Evaluate on test set ---
        model.eval()
        test_loss = 0.0
        n_test = 0
        with torch.no_grad():
            for obs_batch, act_batch in test_loader:
                obs_batch = obs_batch.to(device)
                act_batch = act_batch.to(device)
                pred = model(obs_batch)
                loss = criterion(pred, act_batch)
                test_loss += loss.item()
                n_test += 1

        test_loss = test_loss / max(n_test, 1)
        test_losses.append(test_loss)

        # Save best model
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'test_loss': test_loss,
                'config': {
                    'T': T, 'C_IN': C_IN, 'F_FILTERS': F_FILTERS,
                    'N_RRM': N_RRM, 'R_RATIO': R_RATIO, 'K_SIZE': K_SIZE,
                    'DROPOUT': DROPOUT
                }
            }, OUTPUT_DIR / 'best_model.pt')

        # Save checkpoints every 50 epochs
        if epoch % 50 == 0:
            torch.save(model.state_dict(), OUTPUT_DIR / f'checkpoint_epoch_{epoch}.pt')

        # Print progress
        if epoch % 10 == 0 or epoch == 1:
            lr_now = scheduler.get_last_lr()[0]
            marker = " *BEST*" if test_loss <= best_test_loss else ""
            print(f"Epoch {epoch:4d}/{EPOCHS} | "
                  f"Train MAE: {train_loss:.6f} | "
                  f"Test MAE: {test_loss:.6f} | "
                  f"LR: {lr_now:.2e}{marker}")

    # Save loss history
    np.savez(OUTPUT_DIR / 'loss_history.npz',
             train_losses=np.array(train_losses),
             test_losses=np.array(test_losses))

    print(f"\nTraining complete. Best test MAE: {best_test_loss:.6f}")
    print(f"Model saved to: {OUTPUT_DIR / 'best_model.pt'}")

    return model, train_dataset, test_dataset


# ============================================================
# Evaluation: compute trajectory errors (m-ATE and SE metrics)
# ============================================================
def evaluate(model, test_dataset, device='cpu'):
    """
    Evaluate model on test data using paper's metrics:
    - Per-step RMSE of predicted delta_pose vs ground truth
    - Accumulated trajectory error (m-ATE)
    """
    print("\n=== Evaluation ===")
    model.eval()
    model.to(device)

    # Load normalization stats
    with open(OUTPUT_DIR / 'norm_stats.json') as f:
        stats = json.load(f)
    act_mean = np.array(stats['act_mean'])
    act_std = np.array(stats['act_std'])

    loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for obs_batch, act_batch in loader:
            obs_batch = obs_batch.to(device)
            pred = model(obs_batch).cpu().numpy()
            target = act_batch.numpy()
            all_preds.append(pred)
            all_targets.append(target)

    preds = np.concatenate(all_preds, axis=0)    # (N, 3) normalized
    targets = np.concatenate(all_targets, axis=0) # (N, 3) normalized

    # Unnormalize
    preds_real = preds * act_std + act_mean
    targets_real = targets * act_std + act_mean

    # Per-step errors
    errors = preds_real - targets_real
    rmse = np.sqrt(np.mean(errors**2, axis=0))
    mae = np.mean(np.abs(errors), axis=0)

    print(f"\nPer-step errors ({len(preds)} predictions):")
    print(f"  RMSE  Δx: {rmse[0]*100:.3f} cm   Δy: {rmse[1]*100:.3f} cm   Δyaw: {np.degrees(rmse[2]):.4f}°")
    print(f"  MAE   Δx: {mae[0]*100:.3f} cm   Δy: {mae[1]*100:.3f} cm   Δyaw: {np.degrees(mae[2]):.4f}°")

    # Compare with raw wheel odometry baseline
    # Raw wheel odom is in observations columns 3,4,5 (wheel_vx, wheel_vy, wheel_vyaw)
    # The actions (targets) are ground truth delta_pose from cuVSLAM
    # "Baseline" = what wheel odom predicts as delta_pose (wheel_v * dt)
    data = np.load(TEST_NPZ, allow_pickle=True)
    obs_all = data['observations']
    act_all = data['actions']

    # For each valid index in test_dataset, get the raw wheel odom prediction
    dt = 1.0 / 10.0  # 10Hz
    baseline_preds = []
    gt_actions = []
    for idx in range(len(test_dataset)):
        i = test_dataset.valid_indices[idx]
        # Raw wheel odom: columns 3,4,5 are wheel_vx, wheel_vy, wheel_vyaw
        wheel_v = obs_all[i, 3:6]  # (vx, vy, vyaw) in m/s and rad/s
        baseline_delta = wheel_v * dt  # simple integration
        baseline_preds.append(baseline_delta)
        gt_actions.append(act_all[i])

    baseline_preds = np.array(baseline_preds)
    gt_actions = np.array(gt_actions)

    baseline_errors = baseline_preds - gt_actions
    baseline_rmse = np.sqrt(np.mean(baseline_errors**2, axis=0))
    baseline_mae = np.mean(np.abs(baseline_errors), axis=0)

    print(f"\nBaseline (raw wheel odom) errors:")
    print(f"  RMSE  Δx: {baseline_rmse[0]*100:.3f} cm   Δy: {baseline_rmse[1]*100:.3f} cm   Δyaw: {np.degrees(baseline_rmse[2]):.4f}°")
    print(f"  MAE   Δx: {baseline_mae[0]*100:.3f} cm   Δy: {baseline_mae[1]*100:.3f} cm   Δyaw: {np.degrees(baseline_mae[2]):.4f}°")

    # Improvement
    print(f"\nImprovement over baseline:")
    for i, name in enumerate(['Δx', 'Δy', 'Δyaw']):
        pct = (1.0 - rmse[i] / baseline_rmse[i]) * 100
        print(f"  {name}: {pct:+.1f}% RMSE reduction")

    # Accumulated trajectory comparison per episode
    print(f"\n=== Trajectory Accumulation (m-ATE) ===")
    for ep_idx, (ep_start, ep_end) in enumerate(zip(
            test_dataset.episode_starts, test_dataset.episode_ends)):

        ep_len = ep_end - ep_start
        if ep_len < T + 10:  # skip very short episodes
            continue

        # Get predictions for this episode
        ep_mask = (test_dataset.valid_indices >= ep_start) & \
                  (test_dataset.valid_indices <= ep_end)
        ep_preds = preds_real[ep_mask]
        ep_gt = targets_real[np.where(ep_mask)]

        if len(ep_preds) < 10:
            continue

        # Accumulate poses
        gt_traj = np.cumsum(ep_gt, axis=0)
        pred_traj = np.cumsum(ep_preds, axis=0)

        # Also accumulate baseline for this episode
        ep_baseline = baseline_preds[ep_mask]
        baseline_traj = np.cumsum(ep_baseline, axis=0)

        # m-ATE: mean absolute trajectory error
        model_ate = np.mean(np.sqrt(np.sum((pred_traj[:, :2] - gt_traj[:, :2])**2, axis=1)))
        baseline_ate = np.mean(np.sqrt(np.sum((baseline_traj[:, :2] - gt_traj[:, :2])**2, axis=1)))

        model_ate_theta = np.mean(np.abs(pred_traj[:, 2] - gt_traj[:, 2]))
        baseline_ate_theta = np.mean(np.abs(baseline_traj[:, 2] - gt_traj[:, 2]))

        print(f"  Episode {ep_idx}: {len(ep_preds)} steps, "
              f"Model m-ATE(xy)={model_ate:.4f}m θ={np.degrees(model_ate_theta):.2f}° | "
              f"Baseline m-ATE(xy)={baseline_ate:.4f}m θ={np.degrees(baseline_ate_theta):.2f}°")


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    start_time = time.time()

    model, train_ds, test_ds = train()

    elapsed = time.time() - start_time
    print(f"\nTotal training time: {elapsed:.1f}s ({elapsed/60:.1f} min)")

    # Load best model for evaluation
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(OUTPUT_DIR / 'best_model.pt', map_location=device, weights_only=False)

    model = NavoneOdomCorrector(
        temporal_steps=T, n_channels=C_IN, n_filters=F_FILTERS,
        n_rrm=N_RRM, ratio=R_RATIO, kernel_size=K_SIZE, dropout=DROPOUT
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

    evaluate(model, test_ds, device)
