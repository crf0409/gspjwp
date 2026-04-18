#!/usr/bin/env python3
"""
Run 3DGS training on video frames
Simplified for our use case
"""
import os
import sys
import json
import torch
import subprocess
from pathlib import Path

def main():
    # Paths
    base_dir = Path(".")
    frames_dir = base_dir / "frames"
    scenes_dir = base_dir / "scenes"
    output_dir = base_dir / "output" / "video_model"
    gaussian_splatting_dir = base_dir / "gaussian-splatting"

    if not gaussian_splatting_dir.exists():
        print("Error: gaussian-splatting directory not found")
        return

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check scene file
    scene_file = scenes_dir / "scene.json"
    if not scene_file.exists():
        print(f"Error: scene file not found at {scene_file}")
        return

    # Get image dimensions from scene file
    with open(scene_file, 'r') as f:
        scene_data = json.load(f)
        w, h = scene_data["w"], scene_data["h"]

    # Create dataset directory structure
    dataset_dir = output_dir / "video_dataset"
    dataset_dir.mkdir(exist_ok=True)

    # Create dataset.txt
    dataset_file = dataset_dir / "transforms_train.json"
    if not dataset_file.exists():
        transforms = {
            "camera_model": "OPENCV",
            "fl_x": scene_data["fl_x"],
            "fl_y": scene_data["fl_y"],
            "cx": scene_data["cx"],
            "cy": scene_data["cy"],
            "w": w,
            "h": h,
            "frames": []
        }

        # Add frames
        for frame_info in scene_data["frames"][:5]:  # Use first 5 frames
            frame_path = Path(frame_info["file_path"])
            frame_idx = int(frame_path.stem.split("_")[1]) - 1

            # Create simple transform for each frame
            # Copy frame to dataset directory
            frame_dest = dataset_dir / frame_path.name
            if not frame_dest.exists():
                import shutil
                shutil.copy(frame_path, frame_dest)

            frame_transform = {
                "file_path": frame_path.name,
                "transform_matrix": [
                    [1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 2],  # Fixed z-distance
                    [0, 0, 0, 1]
                ]
            }
            transforms["frames"].append(frame_transform)

        with open(dataset_file, 'w') as f:
            json.dump(transforms, f, indent=2)

    # Build 3DGS submodules
    print("Building 3DGS submodules...")
    os.chdir(gaussian_splatting_dir)

    # Install dependencies
    print("Installing dependencies...")
    subprocess.run([
        "/bin/bash", "-c",
        "source activate crf_dino && pip install diff-gaussian-rasterization fused-ssim simple-knn -i https://pypi.org/simple/ --trusted-host pypi.org --trusted-host files.pythonhosted.org"
    ], check=True)

    # Download pre-trained model (optional)
    # scene_path = "https://github.com/huggingface/diffusers-data/resolve/main/gaussian-splatting/sky_example.zip"
    # print(f"Downloading example scene...")
    # subprocess.run(["wget", scene_path, "-O", "sky_example.zip"], check=True)
    # subprocess.run(["unzip", "sky_example.zip"], check=True)

    # Train
    print("Starting training...")
    train_cmd = [
        "/bin/bash", "-c",
        f"source activate crf_dino && python train.py -s {dataset_dir} -m {output_dir} --iteration 30000 --lr 0.01 --resolution 1 --eval"
    ]

    subprocess.run(train_cmd, check=True)

    print("Training completed!")
    print(f"Model saved in {output_dir}")

    # Find PLY file
    ply_files = list(output_dir.glob("**/*.ply"))
    if ply_files:
        print(f"PLY model found: {ply_files[0]}")
    else:
        print("PLY model not found. Look for 'point_cloud' directory.")

if __name__ == "__main__":
    main()