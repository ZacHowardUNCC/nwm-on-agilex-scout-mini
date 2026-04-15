#!/usr/bin/env python3
"""
Single inference timing script for NWM model.
This script loads a model and runs inference on a single context window to measure speed.
"""

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import yaml
import argparse
import time
import numpy as np
from PIL import Image
from diffusers.models import AutoencoderKL

from diffusion import create_diffusion
from isolated_nwm_infer import model_forward_wrapper
from misc import transform
from models import CDiT_models


def load_sample_context_from_dataset(config, dataset_name):
    """Load a single context window from a dataset for testing."""
    from datasets import EvalDataset

    data_config = config["eval_datasets"][dataset_name]
    dataset = EvalDataset(
        data_folder=data_config["data_folder"],
        data_split_folder=data_config["test"],
        dataset_name=dataset_name,
        image_size=config["image_size"],
        min_dist_cat=config["eval_distance"]["eval_min_dist_cat"],
        max_dist_cat=config["eval_distance"]["eval_max_dist_cat"],
        len_traj_pred=config["eval_len_traj_pred"],
        traj_stride=config["traj_stride"],
        context_size=config["eval_context_size"],
        normalize=config["normalize"],
        transform=transform,
        goals_per_obs=1,
        predefined_index=f"data_splits/{dataset_name}/test/time.pkl",
        traj_names='traj_names.txt'
    )

    # Get first sample
    idxs, obs_image, pred_image, delta, _ = dataset[0]
    return obs_image.unsqueeze(0), delta.unsqueeze(0)


def time_single_inference(model, diffusion, vae, obs_image, action, config, device, num_runs=10):
    """Time a single inference call."""
    latent_size = config['image_size'] // 8
    num_cond = config['eval_context_size']

    # Warmup
    print("Warming up...")
    for _ in range(3):
        _ = model_forward_wrapper(
            (model, diffusion, vae),
            obs_image,
            action,
            None,
            latent_size,
            device,
            num_cond,
            num_goals=1,
            rel_t=None,
            progress=False
        )

    # Time inference
    print(f"Timing {num_runs} inference runs...")
    torch.cuda.synchronize()  # Wait for all operations to complete
    start_time = time.time()

    for _ in range(num_runs):
        pred = model_forward_wrapper(
            (model, diffusion, vae),
            obs_image,
            action,
            None,
            latent_size,
            device,
            num_cond,
            num_goals=1,
            rel_t=None,
            progress=False
        )

    torch.cuda.synchronize()  # Wait for all operations to complete
    end_time = time.time()

    avg_time = (end_time - start_time) / num_runs
    print(".4f")
    print(".1f")

    return pred, avg_time


def main():
    parser = argparse.ArgumentParser(description="Time single NWM inference")
    parser.add_argument("--exp", type=str, required=True, help="experiment config file")
    parser.add_argument("--ckp", type=str, default='0100000', help="checkpoint name")
    parser.add_argument("--dataset", type=str, default='recon', help="dataset to load sample from")
    parser.add_argument("--num_runs", type=int, default=10, help="number of timing runs")
    parser.add_argument("--action", type=str, default='1,0,0', help="action as x,y,yaw (comma-separated)")
    args = parser.parse_args()

    # Parse action
    action_vals = [float(x) for x in args.action.split(',')]
    action = torch.tensor(action_vals).unsqueeze(0)

    # Load config
    with open("config/eval_config.yaml", "r") as f:
        default_config = yaml.safe_load(f)
    config = default_config

    with open(args.exp, "r") as f:
        user_config = yaml.safe_load(f)
    config.update(user_config)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    latent_size = config['image_size'] // 8
    num_cond = config['eval_context_size']

    print("Loading model...")
    model = CDiT_models[config['model']](context_size=num_cond, input_size=latent_size)
    ckp = torch.load(f'{config["results_dir"]}/{config["run_name"]}/checkpoints/{args.ckp}.pth.tar',
                     map_location='cpu', weights_only=False)
    model.load_state_dict(ckp["ema"], strict=True)
    model.eval()
    model.to(device)

    try:
        model = torch.compile(model)
        print("✓ Model compiled successfully")
    except Exception as e:
        print(f"⚠️ torch.compile failed: {e}")

    diffusion = create_diffusion(str(250))
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-ema").to(device)

    # Load sample data
    print(f"Loading sample from {args.dataset} dataset...")
    obs_image, _ = load_sample_context_from_dataset(config, args.dataset)
    obs_image = obs_image.to(device)
    action = action.to(device)

    print(f"Context shape: {obs_image.shape}")
    print(f"Action: {action.squeeze().cpu().numpy()}")

    # Time inference
    pred, avg_time = time_single_inference(model, diffusion, vae, obs_image, action, config, device, args.num_runs)

    print(f"Prediction shape: {pred.shape}")
    print("Done!")


if __name__ == "__main__":
    main()
