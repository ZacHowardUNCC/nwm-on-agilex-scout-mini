#!/usr/bin/env python3
"""
Create index files for kitchen dataset evaluation.
"""

import pickle
from pathlib import Path

# Configuration
kitchen_dir = Path("/home/skapse/workspace/nwm-on-agilex-scout-mini/data/kitchen")
splits_dir = Path("/home/skapse/workspace/nwm-on-agilex-scout-mini/data_splits/kitchen")

# Parameters from config
trajectory_eval_context_size = 4
trajectory_eval_len_traj_pred = 8
min_dist_cat = 8
max_dist_cat = 8
traj_stride = 8

# Get trajectory directories
trajectories = sorted([d.name for d in kitchen_dir.iterdir() if d.is_dir()])

print(f"Found trajectories: {trajectories}")

# Create rollout_traj_names.txt
rollout_path = splits_dir / "test" / "rollout_traj_names.txt"
with open(rollout_path, "w") as f:
    for traj in trajectories:
        f.write(f"{traj}\n")
print(f"✓ Created {rollout_path}")

# Create train traj_names.txt
train_path = splits_dir / "train" / "traj_names.txt"
with open(train_path, "w") as f:
    for traj in trajectories:
        f.write(f"{traj}\n")
print(f"✓ Created {train_path}")

# Create navigation_eval.pkl with evaluation indices
# For each trajectory, create samples at regular intervals
index_to_data = []

for traj_name in trajectories:
    traj_dir = kitchen_dir / traj_name
    pkl_file = traj_dir / "traj_data.pkl"
    
    # Load trajectory to get length
    with open(pkl_file, "rb") as f:
        traj_data = pickle.load(f)
    
    traj_len = len(traj_data["position"])
    print(f"\n{traj_name}: {traj_len} frames")
    
    # Generate evaluation indices similar to BaseDataset._build_index
    begin_time = trajectory_eval_context_size - 1
    end_time = traj_len - trajectory_eval_len_traj_pred
    
    if begin_time >= end_time:
        print(f"  ⚠️  Trajectory too short for evaluation (need at least {trajectory_eval_context_size + trajectory_eval_len_traj_pred})")
        print(f"  Available: {traj_len}, Required: {trajectory_eval_context_size + trajectory_eval_len_traj_pred}")
        continue
    
    count = 0
    for curr_time in range(begin_time, end_time, traj_stride):
        max_goal_distance = min(max_dist_cat, traj_len - curr_time - 1)
        min_goal_distance = max(min_dist_cat, -curr_time)
        index_to_data.append((traj_name, curr_time, min_goal_distance, max_goal_distance))
        count += 1
    
    print(f"  Generated {count} evaluation samples")

print(f"\nTotal evaluation samples: {len(index_to_data)}")

# Save navigation_eval.pkl
eval_pkl_path = splits_dir / "test" / "navigation_eval.pkl"
with open(eval_pkl_path, "wb") as f:
    pickle.dump(index_to_data, f)
print(f"✓ Created {eval_pkl_path}")

print("\n" + "=" * 60)
print("✓ Kitchen dataset splits created successfully!")
print("=" * 60)
