#!/usr/bin/env python3
"""
Batch extract training data from all mcap bags in lai3.
Reads mcap files directly (no Mosaico server needed).
Extracts: cmd_vel, odom, imu, current_pose → synced at 10Hz → .npz

Run with: /home/lucid25/ai-agent/sam3_venv/bin/python training/batch_extract_bags.py
"""

import numpy as np
from pathlib import Path
from mcap_ros2.reader import read_ros2_messages
import math
import time
import traceback

# ============================================================
# Config
# ============================================================
BAG_DIR = Path("/home/lucid25/Downloads/lavoAI_logs/lai3")
OUTPUT_DIR = Path("/home/lucid25/ai-agent/lerobot/data/lai3_npz")
TARGET_FPS = 10
DT = 1.0 / TARGET_FPS

# Topics we need
TOPICS = ["/cmd_vel", "/odom", "/zed/zed_node/imu/data", "/current_pose"]

# Outlier filter (same as extract_training_data.py)
MAX_DISPLACEMENT = 0.15   # 15cm per 100ms
MAX_DYAW = np.radians(10)
MIN_EPISODE_STEPS = 10


def quat_to_yaw(qx, qy, qz, qw):
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def extract_one_bag(mcap_path):
    """
    Extract synchronized sensor data from a single mcap bag.
    Returns observations (N, 9), actions (N-1, 3), episode info, or None if failed.
    """
    # Read all messages from required topics
    raw = {t: [] for t in TOPICS}

    try:
        for msg in read_ros2_messages(str(mcap_path), topics=TOPICS):
            topic = msg.channel.topic
            t_sec = msg.log_time.timestamp()  # datetime → float seconds

            if topic == "/cmd_vel":
                m = msg.ros_msg
                raw[topic].append({
                    't': t_sec,
                    'vx': m.linear.x,
                    'vy': m.linear.y,
                    'vyaw': m.angular.z,
                })
            elif topic == "/odom":
                m = msg.ros_msg
                raw[topic].append({
                    't': t_sec,
                    'vx': m.twist.twist.linear.x,
                    'vy': m.twist.twist.linear.y,
                    'vyaw': m.twist.twist.angular.z,
                })
            elif topic == "/zed/zed_node/imu/data":
                m = msg.ros_msg
                raw[topic].append({
                    't': t_sec,
                    'gz': m.angular_velocity.z,
                    'ax': m.linear_acceleration.x,
                    'ay': m.linear_acceleration.y,
                })
            elif topic == "/current_pose":
                m = msg.ros_msg
                # Could be PoseStamped (has .pose) or Pose (direct)
                p = m.pose if hasattr(m, 'pose') else m
                raw[topic].append({
                    't': t_sec,
                    'x': p.position.x,
                    'y': p.position.y,
                    'qx': p.orientation.x,
                    'qy': p.orientation.y,
                    'qz': p.orientation.z,
                    'qw': p.orientation.w,
                })
    except Exception as e:
        print(f"    Error reading bag: {e}")
        return None

    # Check we have data from required topics (cmd_vel can be sparse)
    counts = {t: len(raw[t]) for t in TOPICS}
    # Need odom, imu, current_pose. cmd_vel can be 0 (robot idle) — fill with zeros
    if counts['/odom'] < 10 or counts['/zed/zed_node/imu/data'] < 10 or counts['/current_pose'] < 10:
        print(f"    Insufficient data: {counts}")
        return None
    if counts['/cmd_vel'] == 0:
        # No commands — create a single zero entry at the start
        t0 = min(raw[t][0]['t'] for t in TOPICS if raw[t])
        raw['/cmd_vel'] = [{'t': t0, 'vx': 0.0, 'vy': 0.0, 'vyaw': 0.0}]

    # Find common time range
    t_starts = [raw[t][0]['t'] for t in TOPICS]
    t_ends = [raw[t][-1]['t'] for t in TOPICS]
    t_start = max(t_starts)
    t_end = min(t_ends)

    if t_end - t_start < 2.0:  # less than 2 seconds overlap
        print(f"    Insufficient time overlap: {t_end - t_start:.1f}s")
        return None

    # Create uniform time grid at TARGET_FPS
    n_steps = int((t_end - t_start) * TARGET_FPS)
    times = np.array([t_start + i * DT for i in range(n_steps)])

    # Sample-and-hold interpolation (same as Mosaico's SynchHold)
    def sample_hold(data_list, times, fields):
        """For each target time, find the most recent message."""
        data_times = np.array([d['t'] for d in data_list])
        result = np.zeros((len(times), len(fields)))

        for i, t in enumerate(times):
            # Find most recent message at or before time t
            idx = np.searchsorted(data_times, t, side='right') - 1
            if idx < 0:
                idx = 0
            for j, field in enumerate(fields):
                result[i, j] = data_list[idx][field]

        return result

    # Extract each topic to aligned arrays
    cmd = sample_hold(raw["/cmd_vel"], times, ['vx', 'vy', 'vyaw'])
    odom = sample_hold(raw["/odom"], times, ['vx', 'vy', 'vyaw'])
    imu = sample_hold(raw["/zed/zed_node/imu/data"], times, ['gz', 'ax', 'ay'])
    pose = sample_hold(raw["/current_pose"], times, ['x', 'y', 'qx', 'qy', 'qz', 'qw'])

    # Build observations: (N, 9)
    observations = np.hstack([cmd, odom, imu]).astype(np.float32)

    # Compute ground truth Δpose from /current_pose
    gt_x = pose[:, 0]
    gt_y = pose[:, 1]
    gt_yaw = np.array([quat_to_yaw(pose[i, 2], pose[i, 3], pose[i, 4], pose[i, 5])
                        for i in range(len(pose))])

    dx = np.diff(gt_x)
    dy = np.diff(gt_y)
    dyaw = np.diff(gt_yaw)
    dyaw = (dyaw + np.pi) % (2 * np.pi) - np.pi  # wrap to [-π, π]
    actions = np.stack([dx, dy, dyaw], axis=1).astype(np.float32)

    # Filter outliers, find contiguous episodes
    displacement = np.sqrt(dx**2 + dy**2)
    valid = (displacement <= MAX_DISPLACEMENT) & (np.abs(dyaw) <= MAX_DYAW)

    episodes = []
    start = None
    for i in range(len(valid)):
        if valid[i] and start is None:
            start = i
        elif not valid[i] and start is not None:
            if i - start >= MIN_EPISODE_STEPS:
                episodes.append((start, i))
            start = None
    if start is not None and len(valid) - start >= MIN_EPISODE_STEPS:
        episodes.append((start, len(valid)))

    if not episodes:
        print(f"    No valid episodes after filtering")
        return None

    ep_starts = np.array([s for s, e in episodes])
    ep_ends = np.array([e for s, e in episodes])
    total_steps = sum(e - s for s, e in episodes)

    return {
        'observations': observations,
        'actions': actions,
        'episode_starts': ep_starts,
        'episode_ends': ep_ends,
        'fps': TARGET_FPS,
        'duration_s': t_end - t_start,
        'total_steps': total_steps,
        'n_episodes': len(episodes),
        'topic_counts': counts,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Find all mcap files
    mcap_files = sorted(BAG_DIR.rglob("*.mcap"))
    print(f"Found {len(mcap_files)} mcap files in {BAG_DIR}")

    # Process each bag
    results = []
    total_steps = 0
    total_episodes = 0
    failed = 0

    for i, mcap_path in enumerate(mcap_files):
        # Create a short name from the path
        parts = mcap_path.relative_to(BAG_DIR).parts
        session = parts[0][:10]  # date part
        recording = parts[-1].replace('.mcap', '').replace('_0', '')
        name = f"{session}_{recording}"

        print(f"\n[{i+1}/{len(mcap_files)}] {name}")
        print(f"  Path: {mcap_path}")
        print(f"  Size: {mcap_path.stat().st_size / 1e6:.0f} MB")

        start = time.time()
        result = extract_one_bag(mcap_path)
        elapsed = time.time() - start

        if result is None:
            failed += 1
            continue

        # Save individual .npz
        out_path = OUTPUT_DIR / f"{name}.npz"
        np.savez(out_path,
                 observations=result['observations'],
                 actions=result['actions'],
                 episode_starts=result['episode_starts'],
                 episode_ends=result['episode_ends'],
                 fps=result['fps'])

        total_steps += result['total_steps']
        total_episodes += result['n_episodes']

        print(f"  Duration: {result['duration_s']:.0f}s | "
              f"Steps: {result['total_steps']} | "
              f"Episodes: {result['n_episodes']} | "
              f"Topics: {result['topic_counts']} | "
              f"Time: {elapsed:.1f}s")

        results.append({
            'name': name,
            'path': str(out_path),
            'duration_s': result['duration_s'],
            'total_steps': result['total_steps'],
            'n_episodes': result['n_episodes'],
        })

    # Combine all into one large training file
    print(f"\n{'='*60}")
    print(f"COMBINING ALL DATA")
    print(f"{'='*60}")

    all_obs = []
    all_act = []
    all_ep_starts = []
    all_ep_ends = []
    offset = 0

    for npz_path in sorted(OUTPUT_DIR.glob("*.npz")):
        if npz_path.name == "combined_training.npz":
            continue
        data = np.load(npz_path, allow_pickle=True)
        obs = data['observations']
        act = data['actions']
        ep_starts = data['episode_starts'] + offset
        ep_ends = data['episode_ends'] + offset

        all_obs.append(obs)
        all_act.append(act)
        all_ep_starts.append(ep_starts)
        all_ep_ends.append(ep_ends)
        offset += len(obs)

    if all_obs:
        combined_obs = np.concatenate(all_obs, axis=0)
        combined_act = np.concatenate(all_act, axis=0)
        combined_starts = np.concatenate(all_ep_starts)
        combined_ends = np.concatenate(all_ep_ends)

        combined_path = OUTPUT_DIR / "combined_training.npz"
        np.savez(combined_path,
                 observations=combined_obs,
                 actions=combined_act,
                 episode_starts=combined_starts,
                 episode_ends=combined_ends,
                 fps=TARGET_FPS)

        print(f"Combined dataset: {combined_path}")
        print(f"  Observations: {combined_obs.shape}")
        print(f"  Actions: {combined_act.shape}")
        print(f"  Episodes: {len(combined_starts)}")
        print(f"  Total steps: {total_steps}")
    else:
        print("No data extracted!")

    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"  Bags processed: {len(mcap_files)}")
    print(f"  Successful: {len(results)}")
    print(f"  Failed: {failed}")
    print(f"  Total episodes: {total_episodes}")
    print(f"  Total steps: {total_steps}")
    print(f"  Output: {OUTPUT_DIR}")


if __name__ == '__main__':
    start = time.time()
    main()
    print(f"\nTotal time: {time.time() - start:.1f}s")
