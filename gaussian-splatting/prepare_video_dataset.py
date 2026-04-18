#!/usr/bin/env python3
"""
Prepare video frames for 3DGS training
Creates the dataset format expected by 3DGS
"""
import os
import json
import cv2
import shutil
from pathlib import Path

def prepare_dataset():
    # Paths
    base_dir = Path(".")
    frames_dir = Path("../frames")
    scenes_dir = Path("../scenes")
    output_dir = Path("output") / "video_dataset"

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load scene information
    scene_file = scenes_dir / "scene.json"
    if not scene_file.exists():
        print("Error: scene.json not found!")
        return

    with open(scene_file, 'r') as f:
        scene_data = json.load(f)

    # Create transforms.json (3DGS format)
    transforms = {
        "camera_model": scene_data["camera_model"],
        "fl_x": scene_data["fl_x"],
        "fl_y": scene_data["fl_y"],
        "cx": scene_data["cx"],
        "cy": scene_data["cy"],
        "w": scene_data["w"],
        "h": scene_data["h"],
        "frames": []
    }

    # Process frames
    print(f"Processing {len(scene_data['frames'])} frames...")

    for frame_idx, frame_info in enumerate(scene_data["frames"][:10]):  # Use first 10 frames
        frame_path_str = frame_info["file_path"]
        frame_path = Path(frame_path_str)

        # Copy frame to output directory
        frame_dest = output_dir / frame_path.name
        if not frame_dest.exists():
            src_path = Path("../") / frame_path_str
            if src_path.exists():
                shutil.copy(src_path, frame_dest)
            else:
                print(f"Warning: {src_path} not found")

        # Get actual image dimensions
        img = cv2.imread(str(frame_path))
        h, w = img.shape[:2]

        # Simple camera pose for video
        # In real usage, you'd get this from COLMAP
        transform_matrix = [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 2.0 + frame_idx * 0.1],  # Slight z offset
            [0, 0, 0, 1]
        ]

        # Add frame to transforms
        frame_data = {
            "file_path": frame_path.name,
            "transform_matrix": transform_matrix,
            "width": w,
            "height": h
        }

        transforms["frames"].append(frame_data)

        print(f"Processed frame {frame_idx + 1}: {frame_path.name}")

    # Save transforms.json
    transforms_file = output_dir / "transforms_train.json"
    with open(transforms_file, 'w') as f:
        json.dump(transforms, f, indent=2)

    print(f"\nDataset prepared!")
    print(f"Output directory: {output_dir}")
    print(f"Transforms saved: {transforms_file}")
    print(f"Frames copied: {len(transforms['frames'])}")

    return str(output_dir)

def main():
    prepare_dataset()

if __name__ == "__main__":
    main()