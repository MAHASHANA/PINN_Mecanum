# PINN Mecanum Odometry Correction

Physics-Informed Neural Network (PINN) for correcting wheel odometry on mecanum-wheeled mobile robots operating on challenging surfaces (wet concrete).

## Problem

Mecanum wheels enable omnidirectional motion but suffer from significant wheel slip, especially lateral (strafing) motion on wet surfaces. Standard wheel odometry drifts ~22.9 cm/m, with lateral error 3x worse than forward.

## Approach

A PINN that combines data-driven learning with physics constraints from mecanum kinematics:

```
L_total = L_data (MSE vs cuVSLAM ground truth)
        + λ × L_physics (mecanum kinematic + IMU consistency constraints)
```

**Physics constraints:**
- Kinematic model: predictions shouldn't deviate far from what wheel encoders predict
- IMU consistency: yaw predictions must agree with gyro integration
- Zero-command: if robot isn't commanded to move, don't predict movement

## Results

| Method | RMSE Δx (cm) | RMSE Δy (cm) | RMSE Δyaw (°) |
|--------|-------------|-------------|---------------|
| Raw Wheel Odom | 2.042 | 2.138 | 0.305 |
| PINN (200K samples) | 2.137 | **1.826** | **0.158** |
| **Improvement** | ~0% | **+14.6%** | **+48.2%** |

Trained on 202,903 synchronized sensor readings from 51 mission bags (159 episodes) on an RTX 5070 Ti in 31 minutes.

## Architecture

- Input: window of 10 timesteps × 9 sensor channels (cmd_vel + wheel encoder + IMU)
- MLP with 4 residual blocks, 128 hidden units, MC Dropout (0.2)
- Output: predicted Δpose (Δx, Δy, Δyaw) in real units
- MC Dropout provides uncertainty estimates for adaptive EKF integration
- 154,499 parameters

## Robot Platform

- **LavoBot Aspen**: Mecanum 4WD pressure washing robot
- **Surface**: Wet concrete (outdoor)
- **Hardware**: NVIDIA Jetson Orin, ZED Camera, IMU, Wheel Encoders
- **Software**: ROS 2 Humble, Nav2, robot_localization (EKF)
- **Ground Truth**: cuVSLAM (NVIDIA Visual SLAM) via `/current_pose`

## Repository Structure

```
training/
├── train_pinn_mecanum.py      # Core PINN architecture + physics constraints
├── train_pinn_full.py         # Full dataset training script
├── sweep_pinn.py              # Hyperparameter sweep (18 configs)
├── batch_extract_bags.py      # ROS2 mcap bags → synced .npz extraction
└── train_navone_reimpl.py     # Navone et al. (2023) baseline reimplementation

outputs/
├── pinn_mecanum_full/         # Best model + evaluation results
└── pinn_sweep/                # Hyperparameter sweep results

docs/
└── project_block_diagram.md   # Detailed system architecture
```

## Data Pipeline

```
ROS2 mcap bags → batch_extract_bags.py → synced .npz at 10Hz → temporal windows → PINN training
```

Sensors aligned via sample-and-hold interpolation (same as Mosaico SyncTransformer):
- IMU @ 200Hz, Wheel Encoders @ 50Hz, cuVSLAM @ 10Hz, cmd_vel @ ~15Hz → all resampled to 10Hz

## References

- Navone et al. (2023) "Online Learning of Wheel Odometry Correction" arXiv:2303.11725
- Tan et al. (2023) "Vehicle State Estimation Combining PINN and UKF-M" Sensors 23(15):6665
- de Curtò & de Zarzà (2024) "Hybrid State Estimation: PINN + Adaptive UKF" Electronics 13(11):2208

## License

MIT
