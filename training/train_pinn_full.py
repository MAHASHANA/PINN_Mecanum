#!/usr/bin/env python3
"""Train PINN with best hyperparams on full 200K+ dataset from lai3."""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import json, time
from train_pinn_mecanum import PINNOdomCorrector, MecanumPhysics, OdomDataset

T=10; C_IN=9; HIDDEN=128; N_LAYERS=4; DROPOUT=0.2
LAMBDA_PHYSICS=0.5; BATCH_SIZE=64; LR=1e-3; DT=0.1; EPOCHS=200

TRAIN_NPZ = Path("data/lai3_npz/combined_training.npz")
TEST_NPZ = Path("data/test_npz/lavobot_test_014.npz")
OUTPUT_DIR = Path("outputs/pinn_mecanum_full")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cuda':
    torch.cuda.empty_cache()
    print(f"  GPU: {torch.cuda.get_device_name(0)}")

# Data
print("\nLoading data...")
train_ds = OdomDataset(TRAIN_NPZ, temporal_steps=T)
test_ds = OdomDataset(TEST_NPZ, temporal_steps=T)
test_ds.obs_mean = train_ds.obs_mean
test_ds.obs_std = train_ds.obs_std

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=(device.type=='cuda'), drop_last=True)
test_loader = DataLoader(test_ds, batch_size=256, shuffle=False,
                         num_workers=2, pin_memory=(device.type=='cuda'))

print(f"Train: {len(train_ds)} windows | Test: {len(test_ds)} windows")

# Model
model = PINNOdomCorrector(temporal_steps=T, n_channels=C_IN, hidden=HIDDEN,
                          n_layers=N_LAYERS, dropout=DROPOUT).to(device)
physics = MecanumPhysics()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

config = {'T':T,'C_IN':C_IN,'HIDDEN':HIDDEN,'N_LAYERS':N_LAYERS,'DROPOUT':DROPOUT,
          'LAMBDA_PHYSICS':LAMBDA_PHYSICS,
          'obs_mean':train_ds.obs_mean.tolist(),'obs_std':train_ds.obs_std.tolist(),
          'act_mean':train_ds.act_mean.tolist(),'act_std':train_ds.act_std.tolist()}
with open(OUTPUT_DIR/'config.json','w') as f:
    json.dump(config, f, indent=2)

# Train
print(f"\nTraining ({EPOCHS} epochs, λ={LAMBDA_PHYSICS})...")
best_test = float('inf')
start = time.time()

for epoch in range(1, EPOCHS+1):
    model.train()
    ed = ep = 0.0; n = 0
    for obs_norm, obs_raw, actions in train_loader:
        obs_norm = obs_norm.to(device)
        obs_raw = obs_raw.to(device)
        actions = actions.to(device)

        optimizer.zero_grad()
        pred = model(obs_norm)
        dl = nn.functional.mse_loss(pred, actions)
        pl, _ = physics.compute_residual(obs_raw, pred, dt=DT)
        loss = dl + LAMBDA_PHYSICS * pl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ed += dl.item(); ep += pl.item(); n += 1

    scheduler.step()

    # Eval every 20 epochs
    if epoch % 20 == 0 or epoch == 1:
        model.eval()
        td = tp = 0.0; nt = 0
        all_p = []; all_t = []
        with torch.no_grad():
            for on, orw, act in test_loader:
                on = on.to(device).float()
                orw = orw.to(device)
                act = act.to(device)
                p = model(on)
                td += nn.functional.mse_loss(p, act).item()
                ploss, _ = physics.compute_residual(orw, p, dt=DT)
                tp += ploss.item(); nt += 1
                all_p.append(p.cpu().numpy())
                all_t.append(act.cpu().numpy())

        tt = td/nt + LAMBDA_PHYSICS * tp/nt
        preds = np.concatenate(all_p)
        targets = np.concatenate(all_t)
        rmse = np.sqrt(np.mean((preds-targets)**2, axis=0))

        mk = ''
        if tt < best_test:
            best_test = tt
            torch.save({'epoch':epoch, 'model_state_dict':model.state_dict(),
                        'test_loss':tt, 'config':config}, OUTPUT_DIR/'best_model.pt')
            mk = ' *BEST*'

        lr_now = scheduler.get_last_lr()[0]
        print(f"Ep {epoch:3d}/{EPOCHS} | Tr d={ed/n:.6f} p={ep/n:.6f} | "
              f"Te d={td/nt:.6f} p={tp/nt:.6f} | "
              f"RMSE dx={rmse[0]*100:.3f}cm dy={rmse[1]*100:.3f}cm "
              f"dyaw={np.degrees(rmse[2]):.3f}° | lr={lr_now:.1e}{mk}")

        if device.type == 'cuda':
            torch.cuda.empty_cache()

elapsed = time.time() - start
print(f"\nTraining: {elapsed:.0f}s ({elapsed/60:.1f} min)")

# === Evaluation ===
print("\n=== Final Evaluation (MC Dropout, 20 samples) ===")
ckpt = torch.load(OUTPUT_DIR/'best_model.pt', map_location=device, weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
print(f"Best model from epoch {ckpt['epoch']}")

model.train()  # MC Dropout on
all_m = []; all_s = []; all_tgt = []
with torch.no_grad():
    for on, _, act in test_loader:
        on = on.to(device).float()
        samples = [model(on).cpu().numpy() for _ in range(20)]
        all_m.append(np.mean(samples, 0))
        all_s.append(np.std(samples, 0))
        all_tgt.append(act.numpy())

preds = np.concatenate(all_m)
unc = np.concatenate(all_s)
tgts = np.concatenate(all_tgt)
err = preds - tgts
rmse = np.sqrt(np.mean(err**2, 0))
mae = np.mean(np.abs(err), 0)

print(f"\nPINN (full 200K training):")
print(f"  RMSE  Δx={rmse[0]*100:.3f}cm  Δy={rmse[1]*100:.3f}cm  Δyaw={np.degrees(rmse[2]):.4f}°")
print(f"  MAE   Δx={mae[0]*100:.3f}cm  Δy={mae[1]*100:.3f}cm  Δyaw={np.degrees(mae[2]):.4f}°")
print(f"  Unc   Δx={unc[:,0].mean()*100:.3f}cm  Δy={unc[:,1].mean()*100:.3f}cm  Δyaw={np.degrees(unc[:,2].mean()):.4f}°")
print(f"  Calibration: {np.mean(np.abs(err)<unc)*100:.1f}% within ±1σ")

# Baseline
d = np.load(str(TEST_NPZ), allow_pickle=True)
bl = np.array([d['observations'][test_ds.valid_indices[i], 3:6]*DT for i in range(len(test_ds))])
gt = np.array([d['actions'][test_ds.valid_indices[i]] for i in range(len(test_ds))])
br = np.sqrt(np.mean((bl-gt)**2, 0))

print(f"\nBaseline (raw wheel odom):")
print(f"  RMSE  Δx={br[0]*100:.3f}cm  Δy={br[1]*100:.3f}cm  Δyaw={np.degrees(br[2]):.4f}°")

print(f"\nImprovement:")
for i, name in enumerate(['Δx', 'Δy', 'Δyaw']):
    pct = (1 - rmse[i]/br[i]) * 100
    print(f"  {name}: {pct:+.1f}%")

np.savez(OUTPUT_DIR/'eval_results.npz', predictions=preds, uncertainties=unc,
         targets=tgts, rmse=rmse, baseline_rmse=br)
print(f"\nSaved to: {OUTPUT_DIR}")
