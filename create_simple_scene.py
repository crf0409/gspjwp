"""
Create a simple scene file for 3DGS from video frames
Assumes camera is fixed and just capturing different viewpoints
"""
import os
import json
from pathlib import Path

def create_scene_file(frames_dir="frames", output_dir=""):
    """Create a simple scene.json for 3DGS training"""
    frames = []

    for img_file in sorted(os.listdir(frames_dir)):
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(frames_dir, img_file)
            # Simple camera path - assume fixed camera position
            # For real scenario, you'd need COLMAP poses
            frame = {
                "file_path": img_path,
                "camera_id": 0,
                "image_id": len(frames)
            }
            frames.append(frame)

    scene_data = {
        "frames": frames,
        "camera_model": "OPENCV",
        "fl_x": 1600,  # Approximate focal length
        "fl_y": 1600,
        "cx": 1920,    # Principal point (approx)
        "cy": 1080,
        "w": 3840,
        "h": 2160,
        "camera_model": "OPENCV",
        "camera_distance": 1.0,
        "pose_scale": 1.0
    }

    output_dir = output_dir or frames_dir.replace("frames", "scenes")
    os.makedirs(output_dir, exist_ok=True)

    scene_file = os.path.join(output_dir, "scene.json")
    with open(scene_file, 'w') as f:
        json.dump(scene_data, f, indent=2)

    print(f"Scene file created: {scene_file}")
    return scene_file

if __name__ == "__main__":
    create_scene_file()