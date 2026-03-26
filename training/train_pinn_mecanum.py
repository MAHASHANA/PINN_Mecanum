#!/usr/bin/env python3
"""
Physics-Informed Neural Network (PINN) for Mecanum Wheel Odometry Correction

Architecture: MLP with residual connections + MC Dropout
Loss: L_data (MSE vs cuVSLAM ground truth) + λ × L_physics (mecanum kinematics residual)

The physics constraint: mecanum kinematic model relates wheel velocities to body velocities.
The PINN learns the RESIDUAL (slip/error) while being constrained by the known kinematics.

References:
- Tan et al. (2023) "Vehicle State Estimation Combining PINN and UKF-M" - Sensors
- de Curtò & de Zarzà (2024) "Hybrid State Estimation: PINN + Adaptive UKF" - Electronics
- Navone et al. (2023) "Online Learning of Wheel Odometry Correction" - arXiv:2303.11725

Run with: /home/lucid25/ai-agent/sam3_venv/bin/python training/train_pinn_mecanum.py
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import json
import time

# ============================================================
# Config
# ============================================================
T = 10              # temporal window (same as Navone)
C_IN = 9            # input channels
HIDDEN = 128        # hidden layer size
N_LAYERS = 4        # number of residual blocks
DROPOUT = 0.1       # MC Dropout rate
LAMBDA_PHYSICS = 0.1  # physics loss weight (tunable)

BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 500
DT = 0.1            # 10 Hz → 0.1s per step

OUTPUT_DIR = Path("/home/lucid25/ai-agent/lerobot/outputs/pinn_mecanum")
TRAIN_NPZ = Path("/home/lucid25/ai-agent/lerobot/data/training_npz/lavobot_physical_ai_001.npz")
TEST_NPZ = Path("/home/lucid25/ai-agent/lerobot/data/test_npz/lavobot_test_014.npz")


# ============================================================
# Mecanum Kinematics Physics Constraint
# ============================================================
class MecanumPhysics:
    """
    Mecanum wheel kinematic model — the physics we "inform" the network with.

    Ideal mecanum kinematics (no slip):
      body_vx   = wheel_vx   (forward velocity from encoders)
      body_vy   = wheel_vy   (lateral velocity from encoders)
      body_vyaw = wheel_vyaw (angular velocity from encoders)

    Therefore:
      delta_x_ideal   = wheel_vx × dt
      delta_y_ideal   = wheel_vy × dt
      delta_yaw_ideal = wheel_vyaw × dt

    The physics residual measures how much the predicted Δpose DEVIATES
    from what the kinematic model predicts. A perfect model on a perfect
    surface would have zero residual. On wet concrete with slip, the
    residual captures the correction needed.

    We also add IMU consistency constraints:
      - Predicted Δyaw should be consistent with IMU gyro_z × dt
      - Predicted accelerations should be consistent with IMU readings
    """

    @staticmethod
    def compute_residual(observations, predicted_delta_pose, dt=0.1):
        """
        Compute physics residual between predicted Δpose and kinematic model.

        Args:
            observations: (batch, T, 9) — last timestep used for kinematics
                channels: [cmd_vx, cmd_vy, cmd_vyaw, wheel_vx, wheel_vy, wheel_vyaw,
                          imu_gz, imu_ax, imu_ay]
            predicted_delta_pose: (batch, 3) — predicted [Δx, Δy, Δyaw]
            dt: timestep duration

        Returns:
            residual: scalar loss — how much prediction violates kinematics
        """
        # Use the LAST timestep in the window for current sensor readings
        current_obs = observations[:, -1, :]  # (batch, 9)

        wheel_vx = current_obs[:, 3]    # wheel encoder forward velocity
        wheel_vy = current_obs[:, 4]    # wheel encoder lateral velocity
        wheel_vyaw = current_obs[:, 5]  # wheel encoder angular velocity
        imu_gz = current_obs[:, 6]      # IMU gyro z
        # imu_ax = current_obs[:, 7]    # IMU accel x (for future use)
        # imu_ay = current_obs[:, 8]    # IMU accel y (for future use)

        pred_dx = predicted_delta_pose[:, 0]
        pred_dy = predicted_delta_pose[:, 1]
        pred_dyaw = predicted_delta_pose[:, 2]

        # Constraint 1: Kinematic model — wheel odom predicts delta pose
        # On ideal surface: Δx = wheel_vx × dt, etc.
        # Residual = how much our prediction differs from kinematic prediction
        kinematic_dx = wheel_vx * dt
        kinematic_dy = wheel_vy * dt
        kinematic_dyaw = wheel_vyaw * dt

        res_kinematic = (
            (pred_dx - kinematic_dx) ** 2 +
            (pred_dy - kinematic_dy) ** 2 +
            (pred_dyaw - kinematic_dyaw) ** 2
        ).mean()

        # Constraint 2: IMU consistency — Δyaw should agree with gyro integration
        imu_dyaw = imu_gz * dt
        res_imu = ((pred_dyaw - imu_dyaw) ** 2).mean()

        # Constraint 3: Command consistency — if cmd_vel = 0, robot shouldn't move
        cmd_vx = current_obs[:, 0]
        cmd_vy = current_obs[:, 1]
        cmd_vyaw = current_obs[:, 2]
        cmd_magnitude = cmd_vx ** 2 + cmd_vy ** 2 + cmd_vyaw ** 2

        # When commands are near zero, predictions should be near zero
        # Soft constraint: weight by inverse of command magnitude
        zero_cmd_mask = (cmd_magnitude < 0.01).float()  # near-zero commands
        res_zero = (
            zero_cmd_mask * (pred_dx ** 2 + pred_dy ** 2 + pred_dyaw ** 2)
        ).mean()

        # Weighted combination of physics residuals
        total_residual = res_kinematic + 0.5 * res_imu + 0.3 * res_zero

        return total_residual, {
            'kinematic': res_kinematic.item(),
            'imu': res_imu.item(),
            'zero_cmd': res_zero.item(),
        }


# ============================================================
# PINN Architecture: MLP with Residual Connections + MC Dropout
# ============================================================
class ResidualBlock(nn.Module):
    """Dense → BatchNorm → ReLU → Dropout → Dense → Add residual"""
    def __init__(self, dim, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),  # MC Dropout — stays active during inference
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))


class PINNOdomCorrector(nn.Module):
    """
    Physics-Informed Neural Network for odometry correction.

    Input: (batch, T, C) — temporal window of sensor readings
    Output: (batch, 3) — predicted [Δx, Δy, Δyaw]

    Also outputs uncertainty via MC Dropout (keep dropout on during inference,
    run multiple forward passes, take mean ± std).
    """
    def __init__(self, temporal_steps=10, n_channels=9, hidden=128,
                 n_layers=4, dropout=0.1):
        super().__init__()

        input_dim = temporal_steps * n_channels  # flatten temporal window

        # Encoder: project to hidden dimension
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Residual blocks
        self.res_blocks = nn.Sequential(*[
            ResidualBlock(hidden, dropout) for _ in range(n_layers)
        ])

        # Decoder: predict Δpose
        self.decoder = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 3),  # Δx, Δy, Δyaw
        )

        total_params = sum(p.numel() for p in self.parameters())
        print(f"PINNOdomCorrector: {total_params:,} parameters")
        print(f"  Input: ({temporal_steps}, {n_channels}) → flatten → {input_dim}")
        print(f"  Hidden: {hidden}, Layers: {n_layers}, Dropout: {dropout}")

    def forward(self, x):
        # x: (batch, T, C)
        batch_size = x.shape[0]
        x = x.reshape(batch_size, -1)  # flatten: (batch, T*C)
        x = self.encoder(x)
        x = self.res_blocks(x)
        x = self.decoder(x)
        return x  # (batch, 3)

    def predict_with_uncertainty(self, x, n_samples=20):
        """MC Dropout inference — run multiple forward passes with dropout ON."""
        self.train()  # keep dropout active
        predictions = []
        with torch.no_grad():
            for _ in range(n_samples):
                pred = self.forward(x)
                predictions.append(pred)

        predictions = torch.stack(predictions)  # (n_samples, batch, 3)
        mean = predictions.mean(dim=0)           # (batch, 3)
        std = predictions.std(dim=0)             # (batch, 3) — uncertainty
        return mean, std


# ============================================================
# Dataset (same as Navone, creates temporal windows)
# ============================================================
class OdomDataset(Dataset):
    def __init__(self, npz_path, temporal_steps=10):
        data = np.load(npz_path, allow_pickle=True)
        self.observations = data['observations'].astype(np.float32)
        self.actions = data['actions'].astype(np.float32)
        self.episode_starts = data['episode_starts']
        self.episode_ends = data['episode_ends']
        self.T = temporal_steps

        # Build valid indices
        self.valid_indices = []
        for ep_start, ep_end in zip(self.episode_starts, self.episode_ends):
            start_idx = ep_start + self.T - 1
            end_idx = min(ep_end, len(self.actions) - 1)
            for i in range(start_idx, end_idx + 1):
                self.valid_indices.append(i)
        self.valid_indices = np.array(self.valid_indices)

        # Normalization stats (per-channel for observations)
        self.obs_mean = self.observations.mean(axis=0)
        self.obs_std = self.observations.std(axis=0) + 1e-8
        self.act_mean = self.actions.mean(axis=0)
        self.act_std = self.actions.std(axis=0) + 1e-8

        print(f"Dataset: {npz_path.name} | {len(self.valid_indices)} windows, "
              f"{len(self.episode_starts)} episodes")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        i = self.valid_indices[idx]
        obs_window = self.observations[i - self.T + 1: i + 1].copy()
        action = self.actions[i].copy()

        # Normalize observations (keep raw for physics constraints)
        obs_norm = (obs_window - self.obs_mean) / self.obs_std
        # Don't normalize actions — predict in real units for physics consistency
        # The physics loss needs real-valued Δpose, not normalized

        return (torch.from_numpy(obs_norm),
                torch.from_numpy(obs_window),  # raw obs for physics constraint
                torch.from_numpy(action))


# ============================================================
# Training Loop
# ============================================================
def train():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load data
    print("\n=== Loading Data ===")
    train_ds = OdomDataset(TRAIN_NPZ, temporal_steps=T)
    test_ds = OdomDataset(TEST_NPZ, temporal_steps=T)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=2, pin_memory=True)

    # Model
    print("\n=== Model ===")
    model = PINNOdomCorrector(
        temporal_steps=T, n_channels=C_IN, hidden=HIDDEN,
        n_layers=N_LAYERS, dropout=DROPOUT
    ).to(device)

    physics = MecanumPhysics()

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    # Save config
    config = {
        'T': T, 'C_IN': C_IN, 'HIDDEN': HIDDEN, 'N_LAYERS': N_LAYERS,
        'DROPOUT': DROPOUT, 'LAMBDA_PHYSICS': LAMBDA_PHYSICS,
        'BATCH_SIZE': BATCH_SIZE, 'LR': LR, 'EPOCHS': EPOCHS, 'DT': DT,
        'obs_mean': train_ds.obs_mean.tolist(),
        'obs_std': train_ds.obs_std.tolist(),
        'act_mean': train_ds.act_mean.tolist(),
        'act_std': train_ds.act_std.tolist(),
    }
    with open(OUTPUT_DIR / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    # Training
    print(f"\n=== Training ({EPOCHS} epochs, λ_physics={LAMBDA_PHYSICS}) ===")
    best_test_loss = float('inf')
    history = {'train_total': [], 'train_data': [], 'train_physics': [],
               'test_total': [], 'test_data': [], 'test_physics': []}

    for epoch in range(1, EPOCHS + 1):
        # --- Train ---
        model.train()
        epoch_data_loss = 0.0
        epoch_physics_loss = 0.0
        n_batches = 0

        for obs_norm, obs_raw, actions in train_loader:
            obs_norm = obs_norm.to(device)
            obs_raw = obs_raw.to(device)
            actions = actions.to(device)

            optimizer.zero_grad()

            # Forward pass
            pred = model(obs_norm)  # (batch, 3) — predicted Δpose in real units

            # Data loss: MSE between prediction and ground truth
            data_loss = nn.functional.mse_loss(pred, actions)

            # Physics loss: kinematic model residual
            physics_loss, _ = physics.compute_residual(obs_raw, pred, dt=DT)

            # Total PINN loss
            total_loss = data_loss + LAMBDA_PHYSICS * physics_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_data_loss += data_loss.item()
            epoch_physics_loss += physics_loss.item()
            n_batches += 1

        scheduler.step()

        avg_data = epoch_data_loss / n_batches
        avg_physics = epoch_physics_loss / n_batches
        avg_total = avg_data + LAMBDA_PHYSICS * avg_physics

        history['train_total'].append(avg_total)
        history['train_data'].append(avg_data)
        history['train_physics'].append(avg_physics)

        # --- Evaluate ---
        model.eval()
        test_data_loss = 0.0
        test_physics_loss = 0.0
        n_test = 0
        with torch.no_grad():
            for obs_norm, obs_raw, actions in test_loader:
                obs_norm = obs_norm.to(device)
                obs_raw = obs_raw.to(device)
                actions = actions.to(device)

                pred = model(obs_norm)
                data_loss = nn.functional.mse_loss(pred, actions)
                physics_loss, _ = physics.compute_residual(obs_raw, pred, dt=DT)

                test_data_loss += data_loss.item()
                test_physics_loss += physics_loss.item()
                n_test += 1

        test_avg_data = test_data_loss / max(n_test, 1)
        test_avg_physics = test_physics_loss / max(n_test, 1)
        test_avg_total = test_avg_data + LAMBDA_PHYSICS * test_avg_physics

        history['test_total'].append(test_avg_total)
        history['test_data'].append(test_avg_data)
        history['test_physics'].append(test_avg_physics)

        # Save best
        if test_avg_total < best_test_loss:
            best_test_loss = test_avg_total
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'test_loss': test_avg_total,
                'test_data_loss': test_avg_data,
                'test_physics_loss': test_avg_physics,
                'config': config,
            }, OUTPUT_DIR / 'best_model.pt')

        if epoch % 50 == 0:
            torch.save(model.state_dict(), OUTPUT_DIR / f'checkpoint_{epoch}.pt')

        if epoch % 10 == 0 or epoch == 1:
            lr_now = scheduler.get_last_lr()[0]
            marker = " *BEST*" if test_avg_total <= best_test_loss else ""
            print(f"Epoch {epoch:4d}/{EPOCHS} | "
                  f"Train: data={avg_data:.6f} phys={avg_physics:.6f} total={avg_total:.6f} | "
                  f"Test: data={test_avg_data:.6f} phys={test_avg_physics:.6f} total={test_avg_total:.6f} | "
                  f"LR={lr_now:.2e}{marker}")

    # Save history
    np.savez(OUTPUT_DIR / 'history.npz', **{k: np.array(v) for k, v in history.items()})
    print(f"\nBest test loss: {best_test_loss:.6f}")
    print(f"Model saved to: {OUTPUT_DIR}")

    return model, train_ds, test_ds


# ============================================================
# Evaluation with Uncertainty
# ============================================================
def evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load config and model
    with open(OUTPUT_DIR / 'config.json') as f:
        config = json.load(f)

    model = PINNOdomCorrector(
        temporal_steps=config['T'], n_channels=config['C_IN'],
        hidden=config['HIDDEN'], n_layers=config['N_LAYERS'],
        dropout=config['DROPOUT']
    ).to(device)

    ckpt = torch.load(OUTPUT_DIR / 'best_model.pt', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Loaded best model from epoch {ckpt['epoch']} (test loss: {ckpt['test_loss']:.6f})")

    # Load test data
    test_ds = OdomDataset(TEST_NPZ, temporal_steps=config['T'])
    # Use training normalization stats
    test_ds.obs_mean = np.array(config['obs_mean'])
    test_ds.obs_std = np.array(config['obs_std'])

    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    # Predict with uncertainty (MC Dropout)
    print("\n=== MC Dropout Inference (20 samples) ===")
    all_means = []
    all_stds = []
    all_targets = []

    for obs_norm, obs_raw, actions in test_loader:
        obs_norm = obs_norm.to(device).float()
        mean, std = model.predict_with_uncertainty(obs_norm, n_samples=20)
        all_means.append(mean.cpu().numpy())
        all_stds.append(std.cpu().numpy())
        all_targets.append(actions.numpy())

    preds = np.concatenate(all_means, axis=0)
    uncertainties = np.concatenate(all_stds, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    # Per-step errors
    errors = preds - targets
    rmse = np.sqrt(np.mean(errors**2, axis=0))
    mae = np.mean(np.abs(errors), axis=0)
    mean_uncertainty = uncertainties.mean(axis=0)

    print(f"\nPINN Model — Per-step errors ({len(preds)} predictions):")
    print(f"  RMSE  Δx: {rmse[0]*100:.3f} cm   Δy: {rmse[1]*100:.3f} cm   Δyaw: {np.degrees(rmse[2]):.4f}°")
    print(f"  MAE   Δx: {mae[0]*100:.3f} cm   Δy: {mae[1]*100:.3f} cm   Δyaw: {np.degrees(mae[2]):.4f}°")
    print(f"  Uncertainty (mean σ):  Δx: {mean_uncertainty[0]*100:.3f} cm   "
          f"Δy: {mean_uncertainty[1]*100:.3f} cm   Δyaw: {np.degrees(mean_uncertainty[2]):.4f}°")

    # Baseline: raw wheel odometry
    data = np.load(TEST_NPZ, allow_pickle=True)
    obs_all = data['observations']
    act_all = data['actions']

    baseline_preds = []
    gt_actions = []
    for idx in range(len(test_ds)):
        i = test_ds.valid_indices[idx]
        wheel_v = obs_all[i, 3:6]
        baseline_preds.append(wheel_v * DT)
        gt_actions.append(act_all[i])

    baseline_preds = np.array(baseline_preds)
    gt_actions = np.array(gt_actions)
    baseline_errors = baseline_preds - gt_actions
    baseline_rmse = np.sqrt(np.mean(baseline_errors**2, axis=0))

    print(f"\nBaseline (raw wheel odom):")
    print(f"  RMSE  Δx: {baseline_rmse[0]*100:.3f} cm   Δy: {baseline_rmse[1]*100:.3f} cm   "
          f"Δyaw: {np.degrees(baseline_rmse[2]):.4f}°")

    print(f"\nImprovement over baseline:")
    for i, name in enumerate(['Δx', 'Δy', 'Δyaw']):
        pct = (1.0 - rmse[i] / baseline_rmse[i]) * 100
        print(f"  {name}: {pct:+.1f}% RMSE reduction")

    # Uncertainty calibration check
    # If uncertainty is well-calibrated, ~68% of errors should fall within ±1σ
    within_1sigma = np.mean(np.abs(errors) < uncertainties)
    print(f"\nUncertainty calibration: {within_1sigma*100:.1f}% of errors within ±1σ "
          f"(ideal: ~68%)")

    # Save results
    np.savez(OUTPUT_DIR / 'eval_results.npz',
             predictions=preds, uncertainties=uncertainties, targets=targets,
             rmse=rmse, baseline_rmse=baseline_rmse)
    print(f"\nResults saved to: {OUTPUT_DIR / 'eval_results.npz'}")


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    start = time.time()
    model, train_ds, test_ds = train()
    elapsed = time.time() - start
    print(f"\nTraining time: {elapsed:.1f}s ({elapsed/60:.1f} min)")

    evaluate()
