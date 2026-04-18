#!/usr/bin/env python3
"""Debug file paths"""
import json
from pathlib import Path

# Load scene data
with open("../scenes/scene.json", 'r') as f:
    scene_data = json.load(f)

print("First frame in scene data:", scene_data["frames"][0]["file_path"])

# Check if file exists
frame_path = Path("../frames/frame_0001.jpg")
print(f"Frame path exists: {frame_path.exists()}")

# List frames
frames_dir = Path("../frames")
if frames_dir.exists():
    print(f"Frames in directory: {list(frames_dir.glob('*.jpg'))[:5]}")