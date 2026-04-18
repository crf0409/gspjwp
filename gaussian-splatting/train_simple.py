"""
Simplified training script for video using 3DGS
"""
import os
import sys
import torch
from pathlib import Path

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from arguments import ModelParams, PipelineParams, OptimizationParams
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render
from tqdm import tqdm
import cv2

def load_frame_as_tensor(image_path):
    """Load frame image as tensor"""
    img = cv2.imread(image_path)
    img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0
    return img.unsqueeze(0)  # Add batch dimension

def main():
    # Simple args
    class Args:
        def __init__(self):
            self.source_path = os.path.dirname(os.path.abspath(__file__))
            self.model_path = os.path.join(self.source_path, "output", "video_model")
            self.sh_degree = 3
            self.white_background = False
            self.optimizer_type = "Adam"
            self.iterations = 30000
            self.learning_rate = 0.001
            self.resolution = 1.0  # Full resolution

    args = Args()
    print(f"Source path: {args.source_path}")

    # Create directories
    os.makedirs(args.model_path, exist_ok=True)
    os.makedirs(os.path.join(args.source_path, "output"), exist_ok=True)

    # Import necessary components
    from scene import Scene, GaussianModel
    print("Components imported successfully")

    # Create scene
    dataset_path = os.path.join(args.source_path, "scenes", "scene.json")
    if not os.path.exists(dataset_path):
        print(f"No scene file at {dataset_path}")
        return

    # Load scene info
    with open(dataset_path, 'r') as f:
        scene_info = json.load(f)

    # Create Gaussian model
    gaussians = GaussianModel(args.sh_degree, args.optimizer_type)
    gaussians.training_setup(OptimizationParams())

    # Create optimizer
    optimizer = torch.optim.Adam(
        gaussians.get_param_groups(),
        lr=args.learning_rate
    )

    # Load frames
    frames_dir = os.path.join(args.source_path, "frames")
    frames_info = scene_info["frames"]
    print(f"Loading {len(frames_info)} frames...")

    # Preload frames (for small dataset)
    frames = []
    for frame_info in frames_info[:5]:  # Use only first 5 frames for speed
        img_path = frame_info["file_path"]
        img_tensor = load_frame_as_tensor(img_path)
        frames.append(img_tensor)

    print(f"Starting training for {args.iterations} iterations...")

    # Simple camera parameters
    w = scene_info["w"]
    h = scene_info["h"]
    fx = scene_info["fl_x"]
    fy = scene_info["fl_y"]
    cx = scene_info["cx"]
    cy = scene_info["cy"]

    # Training loop
    progress_bar = tqdm(range(args.iterations), desc="Training")

    for iteration in progress_bar:
        # Select a random frame
        frame_idx = torch.randint(0, len(frames), (1,)).item()
        gt_image = frames[frame_idx].cuda()

        # Simple camera pose (identity)
        from utils.camera_utils import get_camera
        camera = get_camera(
            w, h,
            fx, fy,
            cx, cy,
            torch.eye(3),  # Identity rotation
            torch.zeros(3)   # No translation
        )

        # Render image
        pipe = PipelineParams()
        render_pkg = render(camera, gaussians, pipe, bg_color=0)

        # Calculate loss
        image = render_pkg["render"]
        l1 = l1_loss(image, gt_image)

        if torch.__version__ >= "1.7.0":
            ssim_value = ssim(image, gt_image)
            loss = l1 + (1.0 - ssim_value.mean()) * 0.2
        else:
            loss = l1

        # Backward pass
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Update progress bar
        progress_bar.set_postfix({'loss': loss.item(), 'l1': l1.item()})

        # Save checkpoint periodically
        if iteration % 1000 == 0:
            checkpoint_path = os.path.join(args.model_path, f"iteration_{iteration}.ckpt")
            torch.save({
                'iteration': iteration,
                'gaussians': gaussians.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, checkpoint_path)

        # Save PLY at the end
        if iteration == args.iterations - 1:
            ply_path = os.path.join(args.model_path, "point_cloud")
            os.makedirs(ply_path, exist_ok=True)
            gaussians.save_ply(ply_path)
            print(f"\nFinal model saved as PLY in {ply_path}")

if __name__ == "__main__":
    main()