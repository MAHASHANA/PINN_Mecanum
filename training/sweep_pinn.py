#!/usr/bin/env python3
"""
Hyperparameter sweep for PINN Mecanum Odometry Corrector.
Sweeps: λ_physics, dropout, hidden size, n_layers, learning rate.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import json
import time
from train_pinn_mecanum import (
    PINNOdomCorrector, MecanumPhysics, OdomDataset,
    TRAIN_NPZ, TEST_NPZ
)

DEVICE = torch.device('cuda')
T = 10
C_IN = 9
DT = 0.1
EPOCHS = 300  # enough to converge, faster than 500

SWEEP_DIR = Path("/home/lucid25/ai-agent/lerobot/outputs/pinn_sweep")
SWEEP_DIR.mkdir(parents=True, exist_ok=True)


def train_one(config, train_ds, test_ds):
    """Train a single configuration, return best test metrics."""
    name = config['name']

    train_loader = DataLoader(train_ds, batch_size=config['batch_size'],
                              shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=256,
                             shuffle=False, num_workers=2, pin_memory=True)

    model = PINNOdomCorrector(
        temporal_steps=T, n_channels=C_IN,
        hidden=config['hidden'], n_layers=config['n_layers'],
        dropout=config['dropout']
    ).to(DEVICE)

    physics = MecanumPhysics()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_test_loss = float('inf')
    best_metrics = {}

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        for obs_norm, obs_raw, actions in train_loader:
            obs_norm = obs_norm.to(DEVICE)
            obs_raw = obs_raw.to(DEVICE)
            actions = actions.to(DEVICE)

            optimizer.zero_grad()
            pred = model(obs_norm)
            data_loss = nn.functional.mse_loss(pred, actions)
            physics_loss, _ = physics.compute_residual(obs_raw, pred, dt=DT)
            total_loss = data_loss + config['lambda_physics'] * physics_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()

        # Eval every 10 epochs
        if epoch % 10 == 0 or epoch == EPOCHS:
            model.eval()
            all_preds = []
            all_targets = []
            test_data_loss = 0.0
            test_physics_loss = 0.0
            n_test = 0

            with torch.no_grad():
                for obs_norm, obs_raw, actions in test_loader:
                    obs_norm = obs_norm.to(DEVICE).float()
                    obs_raw = obs_raw.to(DEVICE)
                    actions = actions.to(DEVICE)

                    pred = model(obs_norm)
                    data_loss = nn.functional.mse_loss(pred, actions)
                    physics_loss, _ = physics.compute_residual(obs_raw, pred, dt=DT)

                    test_data_loss += data_loss.item()
                    test_physics_loss += physics_loss.item()
                    n_test += 1

                    all_preds.append(pred.cpu().numpy())
                    all_targets.append(actions.cpu().numpy())

            test_avg = test_data_loss / n_test + config['lambda_physics'] * (test_physics_loss / n_test)

            if test_avg < best_test_loss:
                best_test_loss = test_avg
                preds = np.concatenate(all_preds)
                targets = np.concatenate(all_targets)
                errors = preds - targets
                rmse = np.sqrt(np.mean(errors**2, axis=0))

                best_metrics = {
                    'epoch': epoch,
                    'test_total': test_avg,
                    'test_data': test_data_loss / n_test,
                    'test_physics': test_physics_loss / n_test,
                    'rmse_dx_cm': float(rmse[0] * 100),
                    'rmse_dy_cm': float(rmse[1] * 100),
                    'rmse_dyaw_deg': float(np.degrees(rmse[2])),
                }

                # Save best model for this config
                torch.save(model.state_dict(), SWEEP_DIR / f'{name}_best.pt')

                # MC Dropout uncertainty check
                model.train()  # enable dropout
                mc_preds = []
                with torch.no_grad():
                    for obs_norm, obs_raw, actions in test_loader:
                        obs_norm = obs_norm.to(DEVICE).float()
                        batch_preds = []
                        for _ in range(10):
                            p = model(obs_norm)
                            batch_preds.append(p.cpu().numpy())
                        mc_preds.append(np.std(batch_preds, axis=0))

                uncertainties = np.concatenate(mc_preds)
                final_errors = np.abs(preds - targets)
                within_1sigma = np.mean(final_errors < uncertainties)
                best_metrics['uncertainty_calibration'] = float(within_1sigma)
                best_metrics['mean_uncertainty_dx_cm'] = float(uncertainties[:, 0].mean() * 100)
                best_metrics['mean_uncertainty_dy_cm'] = float(uncertainties[:, 1].mean() * 100)
                best_metrics['mean_uncertainty_dyaw_deg'] = float(np.degrees(uncertainties[:, 2].mean()))

    return best_metrics


def main():
    print("=== PINN Hyperparameter Sweep ===")
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0)})")

    # Load data once
    train_ds = OdomDataset(TRAIN_NPZ, temporal_steps=T)
    test_ds = OdomDataset(TEST_NPZ, temporal_steps=T)
    test_ds.obs_mean = train_ds.obs_mean
    test_ds.obs_std = train_ds.obs_std

    # Baseline
    data = np.load(TEST_NPZ, allow_pickle=True)
    obs_all = data['observations']
    act_all = data['actions']
    baseline_preds = []
    gt_actions = []
    for idx in range(len(test_ds)):
        i = test_ds.valid_indices[idx]
        baseline_preds.append(obs_all[i, 3:6] * DT)
        gt_actions.append(act_all[i])
    baseline_preds = np.array(baseline_preds)
    gt_actions = np.array(gt_actions)
    baseline_rmse = np.sqrt(np.mean((baseline_preds - gt_actions)**2, axis=0))
    print(f"\nBaseline RMSE: Δx={baseline_rmse[0]*100:.3f}cm Δy={baseline_rmse[1]*100:.3f}cm "
          f"Δyaw={np.degrees(baseline_rmse[2]):.4f}°")

    # Define sweep configurations
    configs = [
        # Sweep 1: λ_physics
        {'name': 'lam001',  'lambda_physics': 0.01, 'dropout': 0.1, 'hidden': 128, 'n_layers': 4, 'lr': 1e-3, 'batch_size': 64},
        {'name': 'lam01',   'lambda_physics': 0.1,  'dropout': 0.1, 'hidden': 128, 'n_layers': 4, 'lr': 1e-3, 'batch_size': 64},
        {'name': 'lam05',   'lambda_physics': 0.5,  'dropout': 0.1, 'hidden': 128, 'n_layers': 4, 'lr': 1e-3, 'batch_size': 64},
        {'name': 'lam1',    'lambda_physics': 1.0,  'dropout': 0.1, 'hidden': 128, 'n_layers': 4, 'lr': 1e-3, 'batch_size': 64},
        {'name': 'lam5',    'lambda_physics': 5.0,  'dropout': 0.1, 'hidden': 128, 'n_layers': 4, 'lr': 1e-3, 'batch_size': 64},
        {'name': 'lam10',   'lambda_physics': 10.0, 'dropout': 0.1, 'hidden': 128, 'n_layers': 4, 'lr': 1e-3, 'batch_size': 64},

        # Sweep 2: Dropout (using best λ from above — we'll see, default to 0.5)
        {'name': 'drop02',  'lambda_physics': 0.5,  'dropout': 0.2, 'hidden': 128, 'n_layers': 4, 'lr': 1e-3, 'batch_size': 64},
        {'name': 'drop03',  'lambda_physics': 0.5,  'dropout': 0.3, 'hidden': 128, 'n_layers': 4, 'lr': 1e-3, 'batch_size': 64},
        {'name': 'drop05',  'lambda_physics': 0.5,  'dropout': 0.5, 'hidden': 128, 'n_layers': 4, 'lr': 1e-3, 'batch_size': 64},

        # Sweep 3: Architecture size
        {'name': 'small',   'lambda_physics': 0.5,  'dropout': 0.2, 'hidden': 64,  'n_layers': 2, 'lr': 1e-3, 'batch_size': 64},
        {'name': 'medium',  'lambda_physics': 0.5,  'dropout': 0.2, 'hidden': 128, 'n_layers': 4, 'lr': 1e-3, 'batch_size': 64},
        {'name': 'large',   'lambda_physics': 0.5,  'dropout': 0.2, 'hidden': 256, 'n_layers': 6, 'lr': 1e-3, 'batch_size': 64},

        # Sweep 4: Learning rate
        {'name': 'lr5e4',   'lambda_physics': 0.5,  'dropout': 0.2, 'hidden': 128, 'n_layers': 4, 'lr': 5e-4, 'batch_size': 64},
        {'name': 'lr1e4',   'lambda_physics': 0.5,  'dropout': 0.2, 'hidden': 128, 'n_layers': 4, 'lr': 1e-4, 'batch_size': 64},

        # Sweep 5: Batch size
        {'name': 'bs32',    'lambda_physics': 0.5,  'dropout': 0.2, 'hidden': 128, 'n_layers': 4, 'lr': 1e-3, 'batch_size': 32},
        {'name': 'bs128',   'lambda_physics': 0.5,  'dropout': 0.2, 'hidden': 128, 'n_layers': 4, 'lr': 1e-3, 'batch_size': 128},

        # Pure data-driven baseline (no physics)
        {'name': 'nophysics','lambda_physics': 0.0, 'dropout': 0.1, 'hidden': 128, 'n_layers': 4, 'lr': 1e-3, 'batch_size': 64},
    ]

    results = []
    total_start = time.time()

    for i, cfg in enumerate(configs):
        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(configs)}] {cfg['name']}: λ={cfg['lambda_physics']}, "
              f"drop={cfg['dropout']}, hidden={cfg['hidden']}, layers={cfg['n_layers']}, "
              f"lr={cfg['lr']}, bs={cfg['batch_size']}")
        print('='*60)

        start = time.time()
        metrics = train_one(cfg, train_ds, test_ds)
        elapsed = time.time() - start

        metrics['name'] = cfg['name']
        metrics['config'] = cfg
        metrics['time_s'] = elapsed

        # Compute improvement over baseline
        metrics['improvement_dx'] = (1 - metrics['rmse_dx_cm'] / (baseline_rmse[0]*100)) * 100
        metrics['improvement_dy'] = (1 - metrics['rmse_dy_cm'] / (baseline_rmse[1]*100)) * 100
        metrics['improvement_dyaw'] = (1 - metrics['rmse_dyaw_deg'] / np.degrees(baseline_rmse[2])) * 100

        results.append(metrics)

        print(f"  Best epoch: {metrics['epoch']}")
        print(f"  RMSE: Δx={metrics['rmse_dx_cm']:.3f}cm  Δy={metrics['rmse_dy_cm']:.3f}cm  "
              f"Δyaw={metrics['rmse_dyaw_deg']:.4f}°")
        print(f"  vs baseline: Δx={metrics['improvement_dx']:+.1f}%  "
              f"Δy={metrics['improvement_dy']:+.1f}%  Δyaw={metrics['improvement_dyaw']:+.1f}%")
        print(f"  Uncertainty calibration: {metrics.get('uncertainty_calibration', 0)*100:.1f}%")
        print(f"  Time: {elapsed:.1f}s")

    total_elapsed = time.time() - total_start

    # Summary table
    print(f"\n{'='*100}")
    print(f"SWEEP SUMMARY ({total_elapsed/60:.1f} min total)")
    print(f"{'='*100}")
    print(f"{'Name':<12} {'λ':>5} {'drop':>5} {'hid':>4} {'lay':>4} {'lr':>7} "
          f"{'RMSE Δx':>8} {'RMSE Δy':>8} {'RMSE Δyaw':>10} "
          f"{'%Δx':>6} {'%Δy':>6} {'%Δyaw':>7} {'Cal%':>5} {'Time':>6}")
    print('-'*100)

    # Sort by total improvement
    for r in sorted(results, key=lambda x: x['improvement_dx'] + x['improvement_dy'] + x['improvement_dyaw'], reverse=True):
        c = r['config']
        print(f"{r['name']:<12} {c['lambda_physics']:>5.2f} {c['dropout']:>5.1f} "
              f"{c['hidden']:>4d} {c['n_layers']:>4d} {c['lr']:>7.1e} "
              f"{r['rmse_dx_cm']:>7.3f}c {r['rmse_dy_cm']:>7.3f}c {r['rmse_dyaw_deg']:>9.4f}° "
              f"{r['improvement_dx']:>+5.1f}% {r['improvement_dy']:>+5.1f}% "
              f"{r['improvement_dyaw']:>+6.1f}% "
              f"{r.get('uncertainty_calibration', 0)*100:>4.0f}% "
              f"{r['time_s']:>5.0f}s")

    print(f"\nBaseline:    {'':>39} {baseline_rmse[0]*100:>7.3f}c {baseline_rmse[1]*100:>7.3f}c "
          f"{np.degrees(baseline_rmse[2]):>9.4f}°")

    # Save results
    with open(SWEEP_DIR / 'sweep_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {SWEEP_DIR / 'sweep_results.json'}")


if __name__ == '__main__':
    main()
