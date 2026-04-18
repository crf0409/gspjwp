#!/usr/bin/env python3
"""
Final training script for Gaussian Splatting
Simplified for video frames
"""
import os
import sys
import json
import torch
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

def main():
    # Paths
    base_dir = Path(".")
    frames_dir = base_dir / "frames"
    output_dir = base_dir / "output" / "final_model"

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if we have frames
    if not frames_dir.exists():
        print("Error: frames directory not found")
        return

    # Get frame files
    frame_files = sorted([f for f in frames_dir.glob("*.jpg")][:10])  # Use 10 frames max

    if not frame_files:
        print("No frame files found")
        return

    print(f"Found {len(frame_files)} frames")

    # Load images
    images = []
    for frame_path in frame_files:
        img = cv2.imread(str(frame_path))
        img = cv2.resize(img, (512, 512))  # Resize to smaller size
        img = img.astype(np.float32) / 255.0
        images.append(img)

    images = torch.stack([torch.tensor(img).permute(2, 0, 1) for img in images])

    # Initialize Gaussian model
    class SimpleGaussianModel:
        def __init__(self, num_points=10000):
            self.num_points = num_points
            # Initialize with random points
            self.xyz = torch.randn(num_points, 3, dtype=torch.float32) * 5.0
            self.features_dc = torch.randn(num_points, 3, dtype=torch.float32)
            self.features_rest = torch.randn(num_points, 45, dtype=torch.float32)
            self.opacities = torch.rand(num_points, dtype=torch.float32)
            self.scales = torch.ones(num_points, 3) * 0.1
            self.rotations = torch.randn(num_points, 4)

            # Normalize rotations
            self.rotations = self.rotations / torch.norm(self.rotations, dim=1, keepdim=True)

        def get_params(self):
            params = []
            params.append(self.xyz.requires_grad_(True))
            params.append(self.features_dc.requires_grad_(True))
            params.append(self.features_rest.requires_grad_(True))
            params.append(self.opacities.requires_grad_(True))
            params.append(self.scales.requires_grad_(True))
            params.append(self.rotations.requires_grad_(True))
            return params

    model = SimpleGaussianModel()
    optimizer = torch.optim.Adam(model.get_params(), lr=0.01)

    # Camera parameters (simplified)
    camera = {
        'position': torch.tensor([0.0, 0.0, 0.0]),
        'look_at': torch.tensor([0.0, 0.0, 1.0]),
        'up': torch.tensor([0.0, 1.0, 0.0])
    }

    # Training loop
    print("Starting training...")
    for iteration in tqdm(range(1000)):
        # Zero gradients
        optimizer.zero_grad()

        # For simplicity, use fixed camera
        # In real implementation, you'd render from different viewpoints

        # Simple loss: minimize difference with first frame
        # This is a simplified version - real implementation uses rasterization
        loss = torch.abs(model.features_dc.mean() - images[0].mean())

        # Backward pass
        loss.backward()
        optimizer.step()

        # Print progress
        if iteration % 100 == 0:
            print(f"Iteration {iteration}: Loss = {loss.item()}")

    # Save model as PLY
    save_ply(model, output_dir / "point_cloud.ply")
    print(f"Model saved as PLY: {output_dir / 'point_cloud.ply'}")

    # Also save as JSON for inspection
    save_json(model, output_dir / "model.json")
    print(f"Model data saved as JSON: {output_dir / 'model.json'}")

def save_ply(model, output_path):
    """Save Gaussian model as PLY file"""
    xyz = model.xyz.detach().cpu().numpy()
    features_dc = model.features_dc.detach().cpu().numpy()
    opacities = model.opacities.detach().cpu().numpy()

    with open(output_path, 'w') as f:
        # PLY header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("property uchar alpha\n")
        f.write("end_header\n")

        # Data
        for i in range(len(xyz)):
            # Position
            x, y, z = xyz[i]
            # Color from features_dc (sigmoid to 0-1)
            r = int(torch.sigmoid(torch.tensor(features_dc[i, 0])) * 255)
            g = int(torch.sigmoid(torch.tensor(features_dc[i, 1])) * 255)
            b = int(torch.sigmoid(torch.tensor(features_dc[i, 2])) * 255)
            # Opacity
            a = int(torch.sigmoid(torch.tensor(opacities[i])) * 255)

            f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b} {a}\n")

def save_json(model, output_path):
    """Save model as JSON for inspection"""
    data = {
        'xyz': model.xyz.detach().cpu().numpy().tolist(),
        'features_dc': model.features_dc.detach().cpu().numpy().tolist(),
        'features_rest': model.features_rest.detach().cpu().numpy().tolist(),
        'opacities': model.opacities.detach().cpu().numpy().tolist(),
        'scales': model.scales.detach().cpu().numpy().tolist(),
        'rotations': model.rotations.detach().cpu().numpy().tolist()
    }

    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)

if __name__ == "__main__":
    main()