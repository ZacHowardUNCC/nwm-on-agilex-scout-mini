#!/usr/bin/env python3
"""
Run one goal-conditioned planning step with NWM + CEM.

This script is meant for online use: it takes a context window and a goal image,
plans an action sequence with the world model, and prints the next action to execute.
"""

import argparse
import json
import os
import time

import lpips
import numpy as np
import torch
import yaml
from PIL import Image
from diffusers.models import AutoencoderKL

from diffusion import create_diffusion
from datasets import TrajectoryEvalDataset
from isolated_nwm_infer import model_forward_wrapper, save_image
from misc import calculate_delta_yaw, get_action_torch, normalize_data, transform, unnormalize_data
from models import CDiT_models


torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


with open("config/data_config.yaml", "r") as f:
    DATA_CONFIG = yaml.safe_load(f)

with open("config/data_hyperparams_plan.yaml", "r") as f:
    PLAN_HYPERPARAMS = yaml.safe_load(f)

ACTION_STATS_TORCH = {}
for key in DATA_CONFIG["action_stats"]:
    ACTION_STATS_TORCH[key] = torch.tensor(DATA_CONFIG["action_stats"][key], dtype=torch.float32)


def load_config(exp_path):
    with open("config/eval_config.yaml", "r") as f:
        config = yaml.safe_load(f)
    with open(exp_path, "r") as f:
        config.update(yaml.safe_load(f))
    return config


def load_model_bundle(config, checkpoint_name, device, compile_model=True):
    latent_size = config["image_size"] // 8
    num_cond = config["eval_context_size"]

    model = CDiT_models[config["model"]](context_size=num_cond, input_size=latent_size)
    checkpoint_path = f'{config["results_dir"]}/{config["run_name"]}/checkpoints/{checkpoint_name}.pth.tar'
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["ema"], strict=True)
    model.eval()
    model.to(device)

    if compile_model:
        try:
            model = torch.compile(model)
            print("Model compiled successfully")
        except Exception as exc:
            print(f"torch.compile failed, continuing without it: {exc}")
    else:
        print("Skipping torch.compile")

    diffusion = create_diffusion(str(20))
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device)
    return model, diffusion, vae, latent_size, num_cond


def parse_context_image_paths(args, num_cond):
    if args.context_images:
        paths = [path.strip() for path in args.context_images.split(",") if path.strip()]
    else:
        paths = sorted(
            os.path.join(args.context_dir, name)
            for name in os.listdir(args.context_dir)
            if name.lower().endswith((".jpg", ".jpeg", ".png"))
        )

    if len(paths) != num_cond:
        raise ValueError(f"Expected exactly {num_cond} context images, found {len(paths)}.")
    return paths


def load_images_from_paths(context_paths, goal_path, device):
    obs_image = torch.stack([transform(Image.open(path).convert("RGB")) for path in context_paths]).unsqueeze(0)
    goal_image = transform(Image.open(goal_path).convert("RGB")).unsqueeze(0).unsqueeze(0)
    return obs_image.to(device), goal_image.to(device)


def load_candidate_actions(candidate_path):
    _, ext = os.path.splitext(candidate_path)
    ext = ext.lower()

    if ext == ".npy":
        candidate_actions = np.load(candidate_path)
    elif ext in {".pt", ".pth"}:
        candidate_actions = torch.load(candidate_path, map_location="cpu", weights_only=False)
        if isinstance(candidate_actions, dict):
            for key in ("candidate_actions", "actions", "samples"):
                if key in candidate_actions:
                    candidate_actions = candidate_actions[key]
                    break
            else:
                raise KeyError(
                    f"Expected one of 'candidate_actions', 'actions', or 'samples' in {candidate_path}."
                )
    elif ext == ".json":
        with open(candidate_path, "r") as f:
            candidate_actions = json.load(f)
    else:
        raise ValueError(
            f"Unsupported candidate action file '{candidate_path}'. Use .npy, .pt, .pth, or .json."
        )

    candidate_actions = torch.as_tensor(candidate_actions, dtype=torch.float32)
    if candidate_actions.ndim != 3 or candidate_actions.shape[-1] not in (2, 3):
        raise ValueError(
            f"Candidate actions must have shape [num_candidates, traj_len, 2 or 3], got {tuple(candidate_actions.shape)}."
        )
    return candidate_actions


def load_sample_from_dataset(config, dataset_name, sample_index, device):
    data_config = config["eval_datasets"][dataset_name]
    dataset = TrajectoryEvalDataset(
        data_folder=data_config["data_folder"],
        data_split_folder=data_config["test"],
        dataset_name=dataset_name,
        image_size=config["image_size"],
        min_dist_cat=config["trajectory_eval_distance"]["min_dist_cat"],
        max_dist_cat=config["trajectory_eval_distance"]["max_dist_cat"],
        len_traj_pred=config["trajectory_eval_len_traj_pred"],
        traj_stride=config["traj_stride"],
        context_size=config["trajectory_eval_context_size"],
        normalize=config["normalize"],
        transform=transform,
        predefined_index=f"data_splits/{dataset_name}/test/navigation_eval.pkl",
        traj_names="rollout_traj_names.txt",
    )

    _, obs_image, goal_image, _, _ = dataset[sample_index]
    return obs_image.unsqueeze(0).to(device), goal_image.unsqueeze(0).to(device)


class OnlinePlanner:
    def __init__(self, args, config, model_bundle, device):
        self.args = args
        self.config = config
        self.model, self.diffusion, self.vae, self.latent_size, self.num_cond = model_bundle
        self.device = device
        self.loss_fn = lpips.LPIPS(net="alex").to(device)
        self.action_stats = {key: value.to(device=device, dtype=torch.float32) for key, value in ACTION_STATS_TORCH.items()}

    def init_mu_sigma(self, dataset_name):
        if dataset_name not in PLAN_HYPERPARAMS:
            raise KeyError(f"Missing planning hyperparameters for dataset '{dataset_name}'.")
        mu = torch.tensor(PLAN_HYPERPARAMS[dataset_name]["mu"], dtype=torch.float32, device=self.device).unsqueeze(0)
        sigma = torch.tensor(PLAN_HYPERPARAMS[dataset_name]["var_scale"], dtype=torch.float32, device=self.device).unsqueeze(0)
        return mu, sigma

    def _convert_xy_to_waypoint_units(self, xy, dataset_name, candidate_units):
        xy = xy.to(self.device, dtype=torch.float32)
        if candidate_units == "metric":
            metric_spacing = DATA_CONFIG[dataset_name]["metric_waypoint_spacing"]
            return xy / metric_spacing
        if candidate_units == "waypoint":
            return xy
        if candidate_units == "normalized":
            return xy
        raise ValueError(f"Unsupported candidate_units='{candidate_units}'.")

    def prepare_candidate_deltas(self, candidate_actions, dataset_name, candidate_representation, candidate_units):
        candidate_actions = candidate_actions.to(self.device, dtype=torch.float32)

        if candidate_representation == "waypoints" and candidate_units == "normalized":
            raise ValueError("Normalized XY values are only supported for per-step deltas, not cumulative waypoints.")

        if candidate_representation == "waypoints":
            waypoint_xy = self._convert_xy_to_waypoint_units(candidate_actions[..., :2], dataset_name, candidate_units)
            delta_xy_unnorm = torch.cat((waypoint_xy[:, :1], waypoint_xy[:, 1:] - waypoint_xy[:, :-1]), dim=1)
            delta_xy = normalize_data(delta_xy_unnorm, self.action_stats)
            if candidate_actions.shape[-1] == 3:
                yaw = candidate_actions[..., 2:3]
                delta_yaw = torch.cat((yaw[:, :1], yaw[:, 1:] - yaw[:, :-1]), dim=1)
            else:
                delta_yaw = calculate_delta_yaw(delta_xy_unnorm)
        elif candidate_representation == "deltas":
            if candidate_units == "normalized":
                delta_xy = candidate_actions[..., :2]
                delta_xy_unnorm = unnormalize_data(delta_xy, self.action_stats)
            else:
                delta_xy_unnorm = self._convert_xy_to_waypoint_units(candidate_actions[..., :2], dataset_name, candidate_units)
                delta_xy = normalize_data(delta_xy_unnorm, self.action_stats)

            if candidate_actions.shape[-1] == 3:
                delta_yaw = candidate_actions[..., 2:3]
            else:
                delta_yaw = calculate_delta_yaw(delta_xy_unnorm)
        else:
            raise ValueError(
                f"Unsupported candidate_representation='{candidate_representation}'. Use 'waypoints' or 'deltas'."
            )

        return torch.cat((delta_xy, delta_yaw.to(delta_xy)), dim=-1)

    @torch.no_grad()
    def rank_candidates(self, obs_image, goal_image, candidate_actions, dataset_name, candidate_representation, candidate_units):
        if obs_image.shape[0] != 1 or goal_image.shape[0] != 1:
            raise ValueError("Candidate ranking currently expects a single observation context and a single goal image.")

        deltas = self.prepare_candidate_deltas(
            candidate_actions,
            dataset_name,
            candidate_representation,
            candidate_units,
        )

        if deltas.shape[1] % self.args.rollout_stride != 0:
            raise ValueError(
                f"Candidate trajectory length {deltas.shape[1]} must be divisible by rollout_stride={self.args.rollout_stride}."
            )

        num_candidates = deltas.shape[0]
        expanded_obs = obs_image.expand(num_candidates, -1, -1, -1, -1)
        expanded_goal = goal_image.squeeze(1).expand(num_candidates, -1, -1, -1)

        losses = []
        pred_images = None
        for repeat_idx in range(self.args.num_repeat_eval):
            preds = self.autoregressive_rollout(expanded_obs, deltas)
            losses.append(self.loss_fn(preds[:, -1], expanded_goal).flatten(0))
            if pred_images is None:
                pred_images = preds.detach().cpu()
            print(
                f"Candidate ranking repeat {repeat_idx + 1}/{self.args.num_repeat_eval}: "
                f"best_lpips={losses[-1].min().item():.4f}"
            )

        mean_loss = torch.stack(losses, dim=0).mean(dim=0)
        sorted_indices = torch.argsort(mean_loss)
        best_index = int(sorted_indices[0].item())

        pred_actions = get_action_torch(deltas[:, :, :2], ACTION_STATS_TORCH).detach().cpu()
        pred_yaw = deltas[:, :, -1].sum(1).detach().cpu()
        return {
            "best_index": best_index,
            "scores": mean_loss.detach().cpu(),
            "sorted_indices": sorted_indices.detach().cpu(),
            "trajectory_xy": pred_actions,
            "final_yaw": pred_yaw,
            "pred_images": pred_images,
        }

    def autoregressive_rollout(self, obs_image, deltas):
        deltas = deltas.unflatten(1, (-1, self.args.rollout_stride)).sum(2)
        preds = []
        curr_obs = obs_image.clone().to(self.device)

        for i in range(deltas.shape[1]):
            curr_delta = deltas[:, i:i + 1]
            pred = model_forward_wrapper(
                (self.model, self.diffusion, self.vae),
                curr_obs,
                curr_delta,
                self.args.rollout_stride,
                self.latent_size,
                self.device,
                self.num_cond,
            ).unsqueeze(1)
            curr_obs = torch.cat((curr_obs, pred), dim=1)
            curr_obs = curr_obs[:, 1:]
            preds.append(pred)

        return torch.cat(preds, dim=1)

    @torch.no_grad()
    def plan(self, obs_image, goal_image, dataset_name):
        mu, sigma = self.init_mu_sigma(dataset_name)
        goal_batch = goal_image.squeeze(1)
        plan_start = time.time()
        print(
            f"Starting CEM planning: opt_steps={self.args.opt_steps}, "
            f"num_samples={self.args.num_samples}, num_repeat_eval={self.args.num_repeat_eval}, "
            f"traj_len={self.args.traj_len}, rollout_stride={self.args.rollout_stride}"
        )

        for step_idx in range(self.args.opt_steps):
            iter_start = time.time()
            sample = torch.randn(self.args.num_samples, 3, device=self.device) * sigma + mu
            deltas = sample[:, :2].unsqueeze(1).repeat(1, self.args.traj_len, 1)
            unnorm_deltas = unnormalize_data(deltas, ACTION_STATS_TORCH)
            delta_yaw = calculate_delta_yaw(unnorm_deltas)
            deltas = torch.cat((deltas, delta_yaw.to(deltas.device)), dim=-1)
            deltas[:, -1, -1] += sample[:, -1] * torch.pi

            expanded_obs = obs_image.repeat(self.args.num_samples, 1, 1, 1, 1)
            expanded_goal = goal_batch.repeat(self.args.num_samples, 1, 1, 1)

            if self.args.num_repeat_eval > 1:
                losses = []
                for _ in range(self.args.num_repeat_eval):
                    preds = self.autoregressive_rollout(expanded_obs, deltas)
                    losses.append(self.loss_fn(preds[:, -1], expanded_goal).flatten(0))
                loss = torch.stack(losses).mean(dim=0)
            else:
                preds = self.autoregressive_rollout(expanded_obs, deltas)
                loss = self.loss_fn(preds[:, -1], expanded_goal).flatten(0)

            topk_idx = torch.argsort(loss)[:self.args.topk]
            topk_action = deltas[topk_idx][:, -1]
            mu = topk_action.mean(dim=0, keepdim=True)
            sigma = topk_action.std(dim=0, keepdim=True)
            print(
                f"CEM step {step_idx + 1}/{self.args.opt_steps}: "
                f"best_lpips={loss[topk_idx[0]].item():.4f}, "
                f"iter_time={time.time() - iter_start:.2f}s"
            )

        final_deltas = mu[:, :2].unsqueeze(1).repeat(1, self.args.traj_len, 1)
        unnorm_deltas = unnormalize_data(final_deltas, ACTION_STATS_TORCH)
        delta_yaw = calculate_delta_yaw(unnorm_deltas)
        final_deltas = torch.cat((final_deltas, delta_yaw.to(final_deltas.device)), dim=-1)
        final_deltas[:, -1, -1] += mu[:, -1] * torch.pi

        preds = self.autoregressive_rollout(obs_image, final_deltas)
        pred_actions = get_action_torch(final_deltas[:, :, :2], ACTION_STATS_TORCH)
        pred_yaw = final_deltas[:, :, -1].sum(1)

        result = {
            "next_action": pred_actions[0, 0].detach().cpu(),
            "trajectory_xy": pred_actions[0].detach().cpu(),
            "final_yaw": pred_yaw[0].detach().cpu(),
            "pred_images": preds.detach().cpu(),
            "goal_score": self.loss_fn(preds[:, -1], goal_batch).flatten(0)[0].detach().cpu(),
            "plan_time_sec": time.time() - plan_start,
        }
        return result


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Run one goal-conditioned planning step with NWM.")
    parser.add_argument("--exp", type=str, required=True, help="Experiment config file.")
    parser.add_argument("--ckp", type=str, default="0100000", help="Checkpoint name.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name for planning hyperparameters.")

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--context_images", type=str, help="Comma-separated list of context image paths.")
    input_group.add_argument("--context_dir", type=str, help="Directory containing exactly context_size images.")
    input_group.add_argument("--sample_dataset", type=str, help="Load a sample from navigation_eval.pkl for quick testing.")

    parser.add_argument("--goal_image", type=str, help="Goal image path. Required unless --sample_dataset is used.")
    parser.add_argument("--sample_index", type=int, default=0, help="Dataset sample index when using --sample_dataset.")

    parser.add_argument("--traj_len", type=int, default=8, help="Planned trajectory length.")
    parser.add_argument("--num_samples", type=int, default=10, help="CEM population size.")
    parser.add_argument("--topk", type=int, default=5, help="Top-k candidates to refit.")
    parser.add_argument("--opt_steps", type=int, default=15, help="Number of CEM iterations.")
    parser.add_argument("--num_repeat_eval", type=int, default=3, help="How many times to score each candidate.")
    parser.add_argument("--rollout_stride", type=int, default=1, help="Temporal stride for rollout.")
    parser.add_argument("--save_pred", type=str, help="Optional path to save the final predicted image.")
    parser.add_argument("--candidate_actions", type=str, help="Optional path to candidate actions [.npy|.pt|.pth|.json]. When set, rank provided candidates instead of running CEM.")
    parser.add_argument("--candidate_representation", type=str, default="waypoints", choices=["waypoints", "deltas"], help="Interpret candidate actions as cumulative local waypoints or per-step deltas.")
    parser.add_argument("--candidate_units", type=str, default="metric", choices=["metric", "waypoint", "normalized"], help="Units for candidate XY values. 'normalized' is only valid for per-step deltas.")
    parser.add_argument("--dump_scores_json", type=str, help="Optional path to save candidate ranking results as JSON.")
    parser.add_argument("--save_ranked_pred_dir", type=str, help="Optional directory to save each candidate's final predicted image.")
    parser.add_argument("--no_compile", action="store_true", help="Skip torch.compile for faster startup / debugging.")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.sample_dataset is None and not args.goal_image:
        parser.error("--goal_image is required unless --sample_dataset is used.")

    config = load_config(args.exp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_bundle = load_model_bundle(config, args.ckp, device, compile_model=not args.no_compile)

    if args.sample_dataset:
        obs_image, goal_image = load_sample_from_dataset(config, args.sample_dataset, args.sample_index, device)
        if args.dataset != args.sample_dataset:
            print(f"Using planning hyperparameters from dataset '{args.dataset}' with sample data from '{args.sample_dataset}'.")
    else:
        context_paths = parse_context_image_paths(args, config["trajectory_eval_context_size"])
        obs_image, goal_image = load_images_from_paths(context_paths, args.goal_image, device)

    planner = OnlinePlanner(args, config, model_bundle, device)
    if args.candidate_actions:
        candidate_actions = load_candidate_actions(args.candidate_actions)
        result = planner.rank_candidates(
            obs_image,
            goal_image,
            candidate_actions,
            args.dataset,
            args.candidate_representation,
            args.candidate_units,
        )

        score_list = result["scores"].numpy().tolist()
        ranked_indices = result["sorted_indices"].numpy().tolist()
        print("Best candidate index:", result["best_index"])
        print("Best candidate LPIPS:", float(result["scores"][result["best_index"]]))
        print("Ranking order:", ranked_indices)
        print("All candidate LPIPS scores:", score_list)
        print("Best candidate XY trajectory:")
        for step_idx, step in enumerate(result["trajectory_xy"][result["best_index"]].numpy().tolist()):
            print(f"  step_{step_idx}: {step}")
        print("Best candidate final yaw (rad):", float(result["final_yaw"][result["best_index"]]))

        if args.save_pred:
            save_image(args.save_pred, result["pred_images"][result["best_index"], -1], unnormalize_img=True)
            print(f"Saved best candidate predicted image to {args.save_pred}")

        if args.save_ranked_pred_dir:
            os.makedirs(args.save_ranked_pred_dir, exist_ok=True)
            for rank, candidate_idx in enumerate(ranked_indices):
                save_path = os.path.join(
                    args.save_ranked_pred_dir,
                    f"rank_{rank:02d}_candidate_{candidate_idx:03d}_lpips_{score_list[candidate_idx]:.4f}.png",
                )
                save_image(save_path, result["pred_images"][candidate_idx, -1], unnormalize_img=True)
            print(f"Saved ranked candidate predictions to {args.save_ranked_pred_dir}")

        if args.dump_scores_json:
            output = {
                "best_index": result["best_index"],
                "scores": score_list,
                "sorted_indices": ranked_indices,
                "best_trajectory_xy": result["trajectory_xy"][result["best_index"]].numpy().tolist(),
                "best_final_yaw": float(result["final_yaw"][result["best_index"]]),
            }
            with open(args.dump_scores_json, "w") as f:
                json.dump(output, f, indent=2)
            print(f"Saved ranking summary to {args.dump_scores_json}")
    else:
        result = planner.plan(obs_image, goal_image, args.dataset)

        next_action = result["next_action"].numpy()
        print("Next action (x, y):", next_action.tolist())
        print("Planned final yaw (rad):", float(result["final_yaw"]))
        print("Goal score (LPIPS):", float(result["goal_score"]))
        print("Planning time (s):", float(result["plan_time_sec"]))
        print("Planned XY trajectory:")
        for step_idx, step in enumerate(result["trajectory_xy"].numpy().tolist()):
            print(f"  step_{step_idx}: {step}")

        if args.save_pred:
            save_image(args.save_pred, result["pred_images"][0, -1], unnormalize_img=True)
            print(f"Saved final predicted image to {args.save_pred}")


if __name__ == "__main__":
    main()
