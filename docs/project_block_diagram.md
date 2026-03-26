# LavoBot Mecanum Odometry Correction — Full Project Block Diagram

## 1. THE PROBLEM

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    LavoBot Aspen Robot                                   │
│                                                                         │
│   Mecanum 4WD wheels on WET CONCRETE                                    │
│   ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐              │
│   │ Wheel FL │  │ Wheel FR │  │ Wheel RL │  │ Wheel RR │              │
│   │ (45° rol)│  │(-45° rol)│  │(-45° rol)│  │ (45° rol)│              │
│   └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘              │
│        │              │              │              │                    │
│        └──────────────┴──────────────┴──────────────┘                   │
│                          │                                              │
│                     WHEEL SLIP                                          │
│              (especially lateral/strafing)                               │
│                          │                                              │
│              Wheel Odometry DRIFTS                                      │
│              22.9 cm/m error                                            │
│              Lateral 3x worse than forward                              │
│                                                                         │
│   Hardware: Jetson Orin + ZED Camera + IMU + Wheel Encoders             │
│   Software: ROS 2 Humble + Nav2 + robot_localization (EKF)              │
└─────────────────────────────────────────────────────────────────────────┘
```

## 2. DATA COLLECTION & STORAGE

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                         DATA PIPELINE                                        │
│                                                                              │
│  ┌─────────────┐     ┌──────────────┐     ┌──────────────────────────────┐  │
│  │  LavoBot     │     │  ROS 2 Bag   │     │  ~/Downloads/lavoAI_logs/    │  │
│  │  Missions    │────>│  Recording   │────>│  lai3/                       │  │
│  │  (wet        │     │  (.mcap)     │     │  ├── 2026-03-05_11-46-58/   │  │
│  │  concrete)   │     │              │     │  ├── 2026-03-05_17-48-55/   │  │
│  └─────────────┘     └──────────────┘     │  ├── ... (21 sessions)       │  │
│                                            │  └── 69 bags total (11 GB)  │  │
│  Topics recorded per bag:                  └──────────────────────────────┘  │
│                                                                              │
│  ┌────────────────────┬────────────────────┬─────────────┐                  │
│  │ Topic              │ Message Type       │ Rate        │                  │
│  ├────────────────────┼────────────────────┼─────────────┤                  │
│  │ /cmd_vel           │ geometry/Twist     │ ~15 Hz      │                  │
│  │ /odom              │ nav/Odometry       │ ~50 Hz      │ ← Wheel encoder │
│  │ /zed/zed_node/     │ sensor/Imu         │ ~200 Hz     │ ← ZED IMU       │
│  │   imu/data         │                    │             │                  │
│  │ /current_pose      │ geometry/Pose      │ ~10 Hz      │ ← cuVSLAM GT    │
│  └────────────────────┴────────────────────┴─────────────┘                  │
│                                                                              │
│  Ground Truth = /current_pose from cuVSLAM (NVIDIA Visual SLAM)             │
│  NOT wheel odometry, NOT AMCL                                                │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 3. DATA EXTRACTION (batch_extract_bags.py)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                     BATCH EXTRACTION PIPELINE                                │
│                                                                              │
│  69 .mcap bags                                                               │
│       │                                                                      │
│       ▼                                                                      │
│  ┌─────────────────────────────────────────────┐                            │
│  │  For each bag:                               │                            │
│  │                                              │                            │
│  │  1. Read all messages (mcap_ros2 library)    │                            │
│  │     /cmd_vel ──────┐                         │                            │
│  │     /odom ─────────┤                         │                            │
│  │     /imu/data ─────┤                         │                            │
│  │     /current_pose ─┘                         │                            │
│  │           │                                  │                            │
│  │  2. Multi-rate alignment (Sample & Hold)     │                            │
│  │     IMU @ 200Hz ─────┐                       │                            │
│  │     Odom @ 50Hz ─────┼──> Aligned @ 10 Hz   │                            │
│  │     Pose @ 10Hz ─────┤                       │                            │
│  │     Cmd @ ~15Hz ─────┘                       │                            │
│  │           │                                  │                            │
│  │  3. Build observation vector (9-dim)         │                            │
│  │     [cmd_vx, cmd_vy, cmd_vyaw,              │                            │
│  │      wheel_vx, wheel_vy, wheel_vyaw,        │                            │
│  │      imu_gz, imu_ax, imu_ay]                │                            │
│  │           │                                  │                            │
│  │  4. Compute ground truth Δpose (3-dim)       │                            │
│  │     From /current_pose consecutive diffs:    │                            │
│  │     [Δx, Δy, Δyaw]                          │                            │
│  │           │                                  │                            │
│  │  5. Outlier filter + episode segmentation    │                            │
│  │     Remove AMCL jumps, cuVSLAM failures      │                            │
│  │           │                                  │                            │
│  │  6. Save as .npz                             │                            │
│  └──────────┼──────────────────────────────────┘                            │
│             ▼                                                                │
│  ┌─────────────────────────────────────────────┐                            │
│  │  combined_training.npz                       │                            │
│  │  observations: (202,903 × 9)                 │                            │
│  │  actions:      (202,852 × 3)                 │                            │
│  │  159 episodes from 51 bags                   │                            │
│  └─────────────────────────────────────────────┘                            │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 4. TEMPORAL WINDOWING (OdomDataset)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  Raw data:  [obs_0] [obs_1] ... [obs_9] [obs_10] [obs_11] ...              │
│                                                                              │
│  Window T=10:                                                                │
│  Sample 1: Input=[obs_0..obs_9] (10×9=90 numbers) → Target=action_9 (3)    │
│  Sample 2: Input=[obs_1..obs_10]                   → Target=action_10       │
│  ...                                                                         │
│  Windows DO NOT cross episode boundaries                                     │
│                                                                              │
│  Result: 201,103 training windows | 18,680 test windows                     │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 5. PINN ARCHITECTURE (154,499 parameters)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  Input: (batch, 10, 9)                                                       │
│       │                                                                      │
│       ▼                                                                      │
│  Flatten → (90,)                                                             │
│       │                                                                      │
│       ▼                                                                      │
│  ┌─────────────────────────────────┐                                        │
│  │ ENCODER                         │                                        │
│  │ Linear(90→128) → BN → ReLU     │                                        │
│  │ → Dropout(0.2)                  │                                        │
│  └─────────────┬───────────────────┘                                        │
│                │                                                             │
│                ▼                                                             │
│  ┌─────────────────────────────────┐                                        │
│  │ 4× RESIDUAL BLOCKS              │                                        │
│  │                                  │                                        │
│  │  Linear(128→128) → BN → ReLU    │                                        │
│  │  → Dropout → Linear(128→128)    │                                        │
│  │  → BN → + input → ReLU          │                                        │
│  │         ↑                        │                                        │
│  │    (residual skip connection)    │                                        │
│  └─────────────┬───────────────────┘                                        │
│                │                                                             │
│                ▼                                                             │
│  ┌─────────────────────────────────┐                                        │
│  │ DECODER                         │                                        │
│  │ Linear(128→64) → ReLU           │                                        │
│  │ → Dropout → Linear(64→3)        │                                        │
│  └─────────────┬───────────────────┘                                        │
│                │                                                             │
│                ▼                                                             │
│  Output: [Δx, Δy, Δyaw] (meters, radians)                                  │
│                                                                              │
│  MC Dropout: 20 forward passes → mean ± std = prediction ± uncertainty      │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 6. HYBRID LOSS FUNCTION

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                                                                              │
│  L_total = L_data + 0.5 × L_physics                                        │
│                                                                              │
│  L_data = MSE(predicted_Δpose, cuVSLAM_ground_truth)                        │
│                                                                              │
│  L_physics = L_kinematic + 0.5 × L_imu + 0.3 × L_zero_cmd                  │
│                                                                              │
│  L_kinematic: (pred_Δx - wheel_vx×dt)² + (pred_Δy - wheel_vy×dt)²         │
│               + (pred_Δyaw - wheel_vyaw×dt)²                                │
│               "Don't deviate too far from encoder kinematics"                │
│                                                                              │
│  L_imu:       (pred_Δyaw - imu_gyro_z×dt)²                                 │
│               "Yaw must agree with IMU gyro"                                 │
│                                                                              │
│  L_zero_cmd:  if cmd_vel≈0: pred_Δx² + pred_Δy² + pred_Δyaw²              │
│               "If not commanded, don't predict movement"                     │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 7. RESULTS

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                                                                              │
│  Method               RMSE Δx    RMSE Δy    RMSE Δyaw                      │
│  ──────────────────   ────────   ────────   ──────────                      │
│  Raw Wheel Odom        2.042cm    2.138cm    0.305°                         │
│  Diffusion Policy      1.935cm    3.675cm    1.770°     ← FAILED           │
│  PINN (3.8K data)      2.050cm    2.494cm    0.131°     ← partial          │
│  PINN (200K data)      2.137cm    1.826cm    0.158°     ← BEST             │
│                                                                              │
│  Improvement (PINN 200K vs baseline):                                        │
│    Δx:   ~0%      (forward odom already accurate)                           │
│    Δy:   +14.6%   (LATERAL SLIP CORRECTION)                                │
│    Δyaw: +48.2%   (IMU physics constraint)                                  │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 8. APPROACHES TRIED

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                                                                              │
│  1. LeRobot Diffusion Policy ────────────────────────────── FAILED          │
│     Wrong architecture for deterministic state estimation                    │
│                                                                              │
│  2. Navone Reimplementation (CNN + SE attention) ────────── WRITTEN         │
│     Code ready, will be baseline comparison in paper                         │
│                                                                              │
│  3. PINN + Mecanum Kinematics ───────────────────────────── WORKING         │
│     +14.6% Δy, +48.2% Δyaw on 200K samples                                │
│                                                                              │
│  4. PINN + Adaptive EKF ─────────────────────────────────── PLANNED         │
│     Feed uncertainty into robot_localization covariance                      │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 9. PLANNED DEPLOYMENT

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                                                                              │
│  Wheel Encoders + IMU + cmd_vel                                              │
│         │                                                                    │
│         ▼                                                                    │
│  ┌──────────────────────┐                                                   │
│  │    PINN ROS 2 Node   │ → /corrected_odom + /odom_confidence              │
│  └──────────┬───────────┘                                                   │
│             │                                                                │
│             ▼                                                                │
│  ┌──────────────────────┐                                                   │
│  │  robot_localization  │ → Adaptive Q based on confidence                  │
│  │  EKF (existing)      │                                                   │
│  └──────────┬───────────┘                                                   │
│             │                                                                │
│             ▼                                                                │
│  ┌──────────────────────┐                                                   │
│  │   Nav2 (unchanged)   │                                                   │
│  └──────────────────────┘                                                   │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```
