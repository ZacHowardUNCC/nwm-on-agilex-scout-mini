#!/usr/bin/env python3
"""Convert raw RECON HDF5 trajectories into the NWM dataset layout.

Expected output per trajectory:

    data/recon/<trajectory_name>/
      0.jpg
      1.jpg
      ...
      traj_data.pkl

The raw RECON release stores each trajectory as one .hdf5 file with encoded
camera images plus jackal position/yaw arrays.
"""

import argparse
import pickle
from io import BytesIO
from pathlib import Path

import h5py
from PIL import Image


def load_split_trajectory_names(split_path):
    with open(split_path, "rb") as f:
        entries = pickle.load(f)
    trajectory_names = []
    seen = set()
    for entry in entries:
        trajectory_name = entry[0]
        if trajectory_name not in seen:
            trajectory_names.append(trajectory_name)
            seen.add(trajectory_name)
    return trajectory_names


def convert_trajectory(hdf5_path, output_root, image_key, overwrite=False):
    trajectory_name = hdf5_path.stem
    output_dir = output_root / trajectory_name
    traj_data_path = output_dir / "traj_data.pkl"

    if traj_data_path.exists() and not overwrite:
        print(f"Skipping existing trajectory: {trajectory_name}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(hdf5_path, "r") as f:
        images = f[image_key]
        position = f["jackal/position"][:, :2]
        yaw = f["jackal/yaw"][:]

        if len(images) != len(position) or len(images) != len(yaw):
            raise ValueError(
                f"Length mismatch in {hdf5_path}: "
                f"images={len(images)}, position={len(position)}, yaw={len(yaw)}"
            )

        for idx, encoded_image in enumerate(images):
            image_path = output_dir / f"{idx}.jpg"
            if image_path.exists() and not overwrite:
                continue
            image = Image.open(BytesIO(encoded_image)).convert("RGB")
            image.save(image_path, "JPEG", quality=95)

    with open(traj_data_path, "wb") as f:
        pickle.dump({"position": position, "yaw": yaw}, f)

    print(f"Converted {trajectory_name}: {len(yaw)} frames")


def main():
    parser = argparse.ArgumentParser(description="Convert raw RECON HDF5 files to NWM format.")
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("/home/skapse/workspace/nwm_data/recon_raw/recon_release"),
        help="Directory containing raw RECON .hdf5 files.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/recon"),
        help="Output directory for NWM-format recon trajectories.",
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=Path("data_splits/recon/test/navigation_eval.pkl"),
        help="Optional split pickle used to restrict conversion to referenced trajectories.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Convert every .hdf5 file in input_dir instead of only split trajectories.",
    )
    parser.add_argument("--image_key", default="images/rgb_left", help="HDF5 image dataset to extract.")
    parser.add_argument("--limit", type=int, help="Convert at most this many trajectories.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    args = parser.parse_args()

    if args.all:
        hdf5_paths = sorted(args.input_dir.glob("*.hdf5"))
    else:
        trajectory_names = load_split_trajectory_names(args.split)
        hdf5_paths = [args.input_dir / f"{name}.hdf5" for name in trajectory_names]

    if args.limit is not None:
        hdf5_paths = hdf5_paths[: args.limit]

    missing = [path for path in hdf5_paths if not path.exists()]
    if missing:
        print(f"Missing {len(missing)} referenced HDF5 files. First few:")
        for path in missing[:10]:
            print(f"  {path}")
        raise FileNotFoundError("Some requested RECON HDF5 files are missing.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Converting {len(hdf5_paths)} trajectories to {args.output_dir}")
    for path in hdf5_paths:
        convert_trajectory(path, args.output_dir, args.image_key, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
