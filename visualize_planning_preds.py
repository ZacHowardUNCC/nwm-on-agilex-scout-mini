#!/usr/bin/env python3
"""Visualize saved planning_eval.py predictions.

The planner saves .pth files with tensors for the observation context, goal image,
predicted final image, planned deltas, LPIPS loss, and ground-truth actions. This
script converts those tensors into PNGs that are easy to inspect.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from misc import unnormalize


def tensor_to_image(tensor):
    tensor = tensor.detach().cpu().to(torch.float32)
    tensor = unnormalize(tensor).clamp(0, 1)
    return tensor.permute(1, 2, 0).numpy()


def planned_xy_from_deltas(deltas):
    return torch.cumsum(deltas[:, :2].detach().cpu().to(torch.float32), dim=0)


def save_image_panel(pred, output_path):
    obs = pred["obs_image"]
    goal = pred["goal_image"].squeeze(0)
    nwm_pred = pred["nwm_preds"]

    fig, axes = plt.subplots(1, obs.shape[0] + 2, figsize=(3 * (obs.shape[0] + 2), 3))
    for idx in range(obs.shape[0]):
        axes[idx].imshow(tensor_to_image(obs[idx]))
        axes[idx].set_title(f"obs {idx}")
        axes[idx].axis("off")

    axes[-2].imshow(tensor_to_image(nwm_pred))
    axes[-2].set_title("pred final")
    axes[-2].axis("off")

    axes[-1].imshow(tensor_to_image(goal))
    axes[-1].set_title("goal")
    axes[-1].axis("off")

    loss = pred["loss"].detach().cpu().to(torch.float32).item()
    fig.suptitle(f"LPIPS loss: {loss:.4f}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_trajectory_plot(pred, output_path):
    planned_xy = planned_xy_from_deltas(pred["deltas"])
    gt_xy = pred["gt_actions"][:, :2].detach().cpu().to(torch.float32)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(0, 0, "ko", label="start")
    ax.plot(planned_xy[:, 0], planned_xy[:, 1], "ro-", label="planned")
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], "bo-", label="ground truth")
    ax.plot(planned_xy[-1, 0], planned_xy[-1, 1], "rx", markersize=10, label="planned end")
    ax.plot(gt_xy[-1, 0], gt_xy[-1, 1], "bx", markersize=10, label="gt end")
    ax.set_title("Planned vs Ground-Truth Actions")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def visualize_file(path, output_dir):
    pred = torch.load(path, map_location="cpu", weights_only=False)
    sample_dir = output_dir / path.parent.name
    sample_dir.mkdir(parents=True, exist_ok=True)

    save_image_panel(pred, sample_dir / "images.png")
    save_trajectory_plot(pred, sample_dir / "trajectory.png")


def main():
    parser = argparse.ArgumentParser(description="Visualize saved planning predictions.")
    parser.add_argument("input", type=Path, help="Path to a preds_*.pth file or a directory containing them.")
    parser.add_argument("--output_dir", type=Path, default=Path("planning_viz"), help="Directory to write PNGs.")
    args = parser.parse_args()

    if args.input.is_file():
        paths = [args.input]
    else:
        paths = sorted(args.input.rglob("preds_*.pth"))

    if not paths:
        raise FileNotFoundError(f"No preds_*.pth files found under {args.input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        visualize_file(path, args.output_dir)
        print(f"Saved visualizations for {path}")

    print(f"Done. Open PNGs under {args.output_dir}")


if __name__ == "__main__":
    main()
