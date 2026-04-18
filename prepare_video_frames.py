"""
Prepare video frames for 3DGS training
Creates camera poses for each frame
"""
import os
import json
import cv2
import torch
import numpy as np
from pathlib import Path

def create_video_scenes():
    """Create camera poses for video frames"""

    base_dir = Path(".")
    frames_dir = base_dir / "frames"
    scenes_dir = base_dir / "scenes"

    # Load scene.json if exists
    scene_file = scenes_dir / "scene.json"
    if not scene_file.exists():
        print(f"Please create {scene_file} first")
        return

    with open(scene_file, 'r') as f:
        scene_data = json.load(f)

    # Load a frame to get image size
    first_frame_path = Path(scene_data["frames"][0]["file_path"])
    img = cv2.imread(str(first_frame_path))
    h, w = img.shape[:2]

    # Update camera parameters based on actual image size
    scene_data["w"] = w
    scene_data["h"] = h
    scene_data["fl_x"] = w * 0.8  # Approximate focal length
    scene_data["fl_y"] = h * 0.8
    scene_data["cx"] = w / 2
    scene_data["cy"] = h / 2

    # Create simple camera path
    # Assume camera is fixed, but sequence captures different views
    num_frames = len(scene_data["frames"])
    camera_distance = 2.0  # Distance from origin

    # For each frame, create simple pose
    for i, frame in enumerate(scene_data["frames"]):
        # Create camera matrix
        fx = scene_data["fl_x"]
        fy = scene_data["fl_y"]
        cx = scene_data["cx"]
        cy = scene_data["cy"]

        # Intrinsic matrix
        K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ])

        # Extrinsic matrix (simple rotation and translation)
        # Identity matrix for now - camera at origin looking forward
        # For video, you might want to add slight camera motion
        angle = 2 * np.pi * i / num_frames * 0.1  # Small rotation
        R = np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1]
        ])

        t = np.array([0, 0, camera_distance])

        # Combine to camera matrix
        camera_matrix = np.dot(K, np.dot(R, np.hstack([np.eye(3), t.reshape(3, 1)])))

        # Add camera info to frame
        frame["camera_matrix"] = camera_matrix.tolist()
        frame["camera_rotation"] = R.tolist()
        frame["camera_translation"] = t.tolist()

        # Skip image data in JSON (will be loaded during training)
        # We'll load images on-demand during training

    # Save updated scene file
    with open(scene_file, 'w') as f:
        json.dump(scene_data, f, indent=2)

    print(f"Updated {scene_file} with camera poses")

    # Create a simpler version for training
    scene_data_simple = {
        "frames": scene_data["frames"],
        "camera_model": "OPENCV",
        "fl_x": scene_data["fl_x"],
        "fl_y": scene_data["fl_y"],
        "cx": scene_data["cx"],
        "cy": scene_data["cy"],
        "w": scene_data["w"],
        "h": scene_data["h"],
        "camera_distance": camera_distance
    }

    # Create a separate simple scene file
    simple_scene_file = scenes_dir / "scene_simple.json"
    with open(simple_scene_file, 'w') as f:
        json.dump(scene_data_simple, f, indent=2)

    print(f"Simple scene file saved as {simple_scene_file}")

if __name__ == "__main__":
    create_video_scenes()