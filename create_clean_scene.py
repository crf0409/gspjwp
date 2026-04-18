"""
Create a clean scene file for 3DGS video training
"""
import os
import json
from pathlib import Path

def create_scene_file():
    """Create a clean scene.json for video frames"""

    frames_dir = "frames"
    scenes_dir = "scenes"
    os.makedirs(scenes_dir, exist_ok=True)

    # Get all image files
    frames = []
    frame_files = sorted([f for f in os.listdir(frames_dir)
                         if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

    # Load first image to get dimensions
    first_img = frame_files[0]
    first_path = os.path.join(frames_dir, first_img)
    img = cv2.imread(first_path)
    h, w = img.shape[:2]

    for i, img_file in enumerate(frame_files):
        frame = {
            "file_path": os.path.join(frames_dir, img_file),
            "camera_id": 0,
            "image_id": i
        }
        frames.append(frame)

    scene_data = {
        "frames": frames,
        "camera_model": "OPENCV",
        "fl_x": w * 0.8,  # Approximate focal length
        "fl_y": h * 0.8,
        "cx": w / 2,
        "cy": h / 2,
        "w": w,
        "h": h,
        "camera_distance": 2.0
    }

    scene_file = os.path.join(scenes_dir, "scene.json")
    with open(scene_file, 'w') as f:
        json.dump(scene_data, f, indent=2)

    print(f"Clean scene file created: {scene_file}")
    return scene_file

if __name__ == "__main__":
    import cv2
    create_scene_file()