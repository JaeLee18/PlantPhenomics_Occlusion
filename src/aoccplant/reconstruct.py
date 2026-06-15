"""End-to-end plant reconstruction pipeline:

  1. Load partial 2D silhouettes for a sample
  2. Complete them using the trained MCT model
  3. Prepare data in NeRF-synthetic format for 3DGS
  4. Run the standard 3D Gaussian Splatting training
  5. Output PLY

Usage:
    python -m aoccplant.reconstruct \
        --checkpoint_path checkpoints/my-syn-plant-recon-epoch=49.ckpt \
        --data_root data \
        --sample_id 0001 \
        --output_dir reconstruction_output/0001 \
        --gs_python /path/to/gaussian_splatting_env/bin/python
"""

import argparse
import os
import json
import math
import subprocess

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from aoccplant.module import InpaintingGAN_V3

# Defaults — override via --gs_dir and --gs_python. The 3DGS submodule lives at
# the repository root, so the default is resolved relative to the working dir.
DEFAULT_GS_DIR = "gaussian-splatting"
DEFAULT_GS_PYTHON = "python"


# ---------------------------------------------------------------------------
# 1. Load partial masks
# ---------------------------------------------------------------------------

def load_partial_masks(data_root, sample_id, image_size):
    """Load partial silhouettes for a sample (train + test splits).

    Returns:
        split_masks: dict mapping split name to list of (1, H, W) tensors
        split_frames: dict mapping split name to list of frame dicts
        fov_x: horizontal field of view in radians
    """
    partial_dir = os.path.join(data_root, "partial", f"{sample_id}_0")

    split_masks = {}
    split_frames = {}
    fov_x = None

    for split in ["train", "test"]:
        tf_path = os.path.join(partial_dir, f"transforms_{split}.json")
        if not os.path.exists(tf_path):
            continue

        with open(tf_path) as f:
            data = json.load(f)
        fov_x = data["camera_angle_x"]

        masks, frames = [], []
        for frame in data["frames"]:
            img_path = os.path.join(
                partial_dir, frame["file_path"].lstrip("./") + ".png"
            )
            if not os.path.exists(img_path):
                continue

            img = Image.open(img_path).convert("L").resize(
                (image_size, image_size)
            )
            tensor = (TF.to_tensor(img) > 0.5).float()  # (1, H, W)
            masks.append(tensor)
            frames.append(frame)

        split_masks[split] = masks
        split_frames[split] = frames

    if fov_x is None:
        raise FileNotFoundError(
            f"No transforms JSON found in {partial_dir}"
        )

    return split_masks, split_frames, fov_x


# ---------------------------------------------------------------------------
# 2. Complete masks with the trained MCT model
# ---------------------------------------------------------------------------

def complete_masks(checkpoint_path, masks_list, device, batch_size=32):
    """Run the MCT model on partial masks to produce completed silhouettes."""
    model = InpaintingGAN_V3.load_from_checkpoint(
        checkpoint_path, map_location=device
    )
    model.eval().to(device)

    completed = []
    with torch.no_grad():
        for i in range(0, len(masks_list), batch_size):
            batch = torch.stack(masks_list[i : i + batch_size]).to(device)
            logits = model(batch)
            binary = (torch.sigmoid(logits) > 0.5).float()
            completed.extend([b.cpu() for b in binary])

    del model
    torch.cuda.empty_cache()
    return completed


# ---------------------------------------------------------------------------
# 3. Prepare NeRF-synthetic data directory for 3DGS
# ---------------------------------------------------------------------------

def prepare_gs_data(data_root, sample_id, split_completed, split_frames,
                    fov_x, output_data_dir, image_size):
    """Save completed masks + transforms in NeRF-synthetic format for 3DGS.

    The 3DGS loader expects:
      <data_dir>/transforms_train.json
      <data_dir>/transforms_test.json
      <data_dir>/train/r_0.png, r_1.png, ...
      <data_dir>/test/r_0.png, r_1.png, ...

    Completed masks are saved as RGBA PNGs:
      - Plant (mask=0): opaque black  → RGBA(0, 0, 0, 255)
      - Background (mask=1): transparent → RGBA(0, 0, 0, 0)

    With -w (white background), 3DGS composites transparent pixels as white.
    """
    os.makedirs(output_data_dir, exist_ok=True)

    for split in ["train", "test"]:
        if split not in split_completed:
            continue

        completed = split_completed[split]
        frames = split_frames[split]
        split_dir = os.path.join(output_data_dir, split)
        os.makedirs(split_dir, exist_ok=True)

        for mask_tensor, frame in zip(completed, frames):
            # mask_tensor: (1, H, W), values 0.0 (plant) or 1.0 (bg)
            mask_np = mask_tensor.squeeze(0).numpy()  # (H, W)

            # Build RGBA: plant=opaque black, background=transparent
            h, w = mask_np.shape
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            plant_mask = mask_np < 0.5
            rgba[plant_mask, 3] = 255  # opaque where plant is

            img = Image.fromarray(rgba, "RGBA")
            file_name = os.path.basename(frame["file_path"]) + ".png"
            img.save(os.path.join(split_dir, file_name))

        # Write transforms JSON (same camera poses, unchanged)
        transforms = {
            "camera_angle_x": fov_x,
            "frames": frames,
        }
        tf_path = os.path.join(output_data_dir, f"transforms_{split}.json")
        with open(tf_path, "w") as f:
            json.dump(transforms, f, indent=4)

    # Remove any stale points3d.ply so 3DGS generates a fresh random one
    stale_ply = os.path.join(output_data_dir, "points3d.ply")
    if os.path.exists(stale_ply):
        os.remove(stale_ply)


# ---------------------------------------------------------------------------
# 4. Run standard 3DGS training
# ---------------------------------------------------------------------------

def run_gs_training(data_dir, model_path, gs_iterations, gpu, gs_dir, gs_python):
    """Launch the standard 3DGS train.py as a subprocess."""
    gs_dir = os.path.abspath(gs_dir)
    cmd = [
        gs_python,
        os.path.join(gs_dir, "train.py"),
        "-s", os.path.abspath(data_dir),
        "-w",                          # white background
        "--model_path", os.path.abspath(model_path),
        "--iterations", str(gs_iterations),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    print(f"  Command: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=gs_dir, env=env, check=True)


def find_output_ply(model_path, gs_iterations):
    """Locate the PLY file produced by 3DGS."""
    ply_path = os.path.join(
        model_path, "point_cloud", f"iteration_{gs_iterations}", "point_cloud.ply"
    )
    if os.path.exists(ply_path):
        return ply_path
    # Fallback: find the latest iteration
    pc_dir = os.path.join(model_path, "point_cloud")
    if os.path.isdir(pc_dir):
        iters = sorted(os.listdir(pc_dir))
        if iters:
            return os.path.join(pc_dir, iters[-1], "point_cloud.ply")
    return None


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        description="Complete partial plant masks and reconstruct 3D via 3DGS"
    )

    # Mask completion
    parser.add_argument("--checkpoint_path", type=str, required=True,
                        help="Path to trained MCT checkpoint (.ckpt)")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Root directory containing partial/")
    parser.add_argument("--sample_id", type=str, required=True,
                        help="Sample ID to reconstruct (e.g. 0001)")
    parser.add_argument("--image_size", type=int, default=128)

    # 3DGS
    parser.add_argument("--gs_iterations", type=int, default=7000,
                        help="3DGS training iterations")
    parser.add_argument("--gs_dir", type=str, default=DEFAULT_GS_DIR,
                        help="Path to gaussian-splatting repo")
    parser.add_argument("--gs_python", type=str, default=DEFAULT_GS_PYTHON,
                        help="Python binary for the 3DGS environment")

    # Output
    parser.add_argument("--output_dir", type=str,
                        default="reconstruction_output",
                        help="Directory for completed masks + 3DGS output")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID")
    return parser


def main():
    args = build_parser().parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda")
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Step 1: Load partial masks ----
    print(f"[1/4] Loading partial masks for sample {args.sample_id} ...")
    split_masks, split_frames, fov_x = load_partial_masks(
        args.data_root, args.sample_id, args.image_size
    )
    total = sum(len(v) for v in split_masks.values())
    print(f"  {total} views, FOV = {math.degrees(fov_x):.1f} deg")

    # ---- Step 2: Complete masks ----
    print("[2/4] Completing masks with MCT model ...")
    all_partial = []
    for split in ["train", "test"]:
        if split in split_masks:
            all_partial.extend(split_masks[split])
    all_completed = complete_masks(args.checkpoint_path, all_partial, device)

    # Split completed masks back by split
    split_completed = {}
    idx = 0
    for split in ["train", "test"]:
        if split in split_masks:
            n = len(split_masks[split])
            split_completed[split] = all_completed[idx : idx + n]
            idx += n

    # Save partial + completed side-by-side for inspection
    mask_dir = os.path.join(args.output_dir, "mask_comparison")
    os.makedirs(mask_dir, exist_ok=True)
    for i, (p, c) in enumerate(zip(all_partial, all_completed)):
        TF.to_pil_image(p).save(os.path.join(mask_dir, f"partial_{i:04d}.png"))
        TF.to_pil_image(c).save(os.path.join(mask_dir, f"completed_{i:04d}.png"))
    print(f"  Saved {len(all_completed)} mask pairs to {mask_dir}")

    # ---- Step 3: Prepare data for 3DGS ----
    print("[3/4] Preparing NeRF-synthetic data for 3DGS ...")
    gs_data_dir = os.path.join(args.output_dir, "gs_data")
    prepare_gs_data(
        args.data_root, args.sample_id,
        split_completed, split_frames,
        fov_x, gs_data_dir, args.image_size,
    )
    print(f"  Data directory: {gs_data_dir}")

    # ---- Step 4: Run 3DGS ----
    print("[4/4] Running 3D Gaussian Splatting training ...")
    gs_model_path = os.path.join(args.output_dir, "gs_model")
    run_gs_training(gs_data_dir, gs_model_path, args.gs_iterations, args.gpu,
                    args.gs_dir, args.gs_python)

    # Locate output PLY
    ply_path = find_output_ply(gs_model_path, args.gs_iterations)

    print("\nReconstruction complete!")
    print(f"  Output directory : {args.output_dir}")
    print(f"  Mask comparison  : {mask_dir}")
    if ply_path and os.path.exists(ply_path):
        print(f"  PLY file         : {ply_path}")
    else:
        print(f"  PLY file         : check {gs_model_path}/point_cloud/")


if __name__ == "__main__":
    main()
