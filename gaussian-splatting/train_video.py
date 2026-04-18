"""
Video-based training script for 3DGS
Simplified for our use case with video frames
"""
import os
import sys
import torch
import json
from pathlib import Path
from tqdm import tqdm

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from scene import Scene, GaussianModel
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render
from utils.general_utils import safe_state, get_expon_lr_func
from utils.image_utils import psnr
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams

class SimpleVideoScene:
    """Simplified scene for video training"""
    def __init__(self, args, source_path=None):
        self.source_path = source_path
        self.sh_degree = args.sh_degree
        self.white_background = args.white_background
        self.evaluated_once = False

        # Load scene configuration
        self.scene_dir = Path(source_path)
        self.frames_dir = self.scene_dir / "frames"
        self.scene_file = self.scene_dir / "scenes" / "scene.json"

        if not self.scene_file.exists():
            print(f"No scene file found at {self.scene_file}")
            sys.exit(1)

        with open(self.scene_file, 'r') as f:
            scene_data = json.load(f)

        self.frames = scene_data["frames"]
        print(f"Loaded {len(self.frames)} frames")

        # Camera parameters (simplified)
        self.camera = {
            "FovX": 60,
            "FovY": 60,
            "width": 3840,
            "height": 2160,
            "fl_x": scene_data.get("fl_x", 1600),
            "fl_y": scene_data.get("fl_y", 1600),
            "cx": scene_data.get("cx", 1920),
            "cy": scene_data.get("cy", 1080),
            "model": scene_data.get("camera_model", "OPENCV")
        }

    def getTrainCameras(self, scale=1.0):
        """Get training cameras with simple camera path"""
        cameras = []

        for i, frame in enumerate(self.frames):
            # Simple camera path for video
            # Assume camera is fixed, but images show different views
            cam = {
                'uid': i,
                'image_path': frame["file_path"],
                'width': self.camera["width"] // int(scale),
                'height': self.camera["height"] // int(scale),
                'fl_x': self.camera["fl_x"] // int(scale),
                'fl_y': self.camera["fl_y"] // int(scale),
                'cx': self.camera["cx"] // int(scale),
                'cy': self.camera["cy"] // int(scale),
                'FovX': self.camera["FovX"],
                'FovY': self.camera["FovY"],
                'model': self.camera["model"]
            }

            # Simple pose - camera at origin looking along z-axis
            # In real scenario, you'd get this from COLMAP
            cam['rotation'] = torch.eye(3)  # Identity rotation
            cam['translation'] = torch.tensor([0, 0, 2.0])  # Fixed camera position

            cameras.append(cam)

        return cameras, 0  # no background

def training_loop(dataset, opt, pipe, args):
    """Simplified training loop"""
    first_iter = 0

    # Create Gaussian model
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    gaussians.training_setup(opt)

    # Create optimizer
    if opt.optimizer_type == "Adam":
        optimizer = torch.optim.Adam(
            gaussians.get_param_groups(),
            lr=opt.learning_rate
        )

    # Create directory for saving
    save_dir = Path(args.model_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Training iterations
    num_iterations = opt.iterations

    print(f"Starting training for {num_iterations} iterations...")

    iteration = first_iter
    progress_bar = tqdm(range(first_iter, num_iterations), desc="Training")

    for iteration in progress_bar:
        # Get train cameras
        train_cameras, bg_color = dataset.getTrainCameras(pipe.resolution)

        # Select a random camera
        idx = torch.randint(0, len(train_cameras), (1,)).item()
        camera = train_cameras[idx]

        # Render image
        render_pkg = render(
            camera,
            gaussians,
            pipe,
            bg_color=bg_color
        )

        # Calculate loss
        image = render_pkg["render"]
        gt_image = torch.tensor(camera["image"] if "image" in camera else
                              torch.from_file(camera["image_path"], "cpu"))
        gt_image = gt_image.to("cuda")

        l1_loss = torch.nn.functional.l1_loss(image, gt_image)

        # Additional SSIM loss if available
        ssim_loss = 0
        if torch.__version__ >= "1.7.0":
            ssim_value = ssim(image, gt_image)
            ssim_loss = (1.0 - ssim_value.mean()) * 0.2
            loss = l1_loss + ssim_loss
        else:
            loss = l1_loss

        # Backward pass
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        # Update progress bar
        progress_bar.set_postfix({
            'loss': loss.item(),
            'l1': l1_loss.item(),
            'ssim': ssim_loss.item() if ssim_loss != 0 else 0
        })

        # Save checkpoint
        if iteration > 0 and iteration % 1000 == 0:
            checkpoint_path = save_dir / f"iteration_{iteration}.ckpt"
            torch.save({
                'iteration': iteration,
                'gaussians': gaussians.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, checkpoint_path)
            print(f"Saved checkpoint at {checkpoint_path}")

    # Final save
    final_path = save_dir / "point_cloud"
    final_path.mkdir(exist_ok=True)

    # Save as PLY
    gaussians.save_ply(final_path)
    print(f"Final model saved as PLY in {final_path}")

    return iteration

def main():
    # Parse arguments
    parser = ArgumentParser(description="Video-based 3DGS training")
    model_params = ModelParams(parser)
    pipeline_params = PipelineParams(parser)
    optimization_params = OptimizationParams(parser)

    args = parser.parse_args()

    # Update for video
    args.source_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    args.model_path = os.path.join(args.source_path, "output", "video_model")

    print(f"Source path: {args.source_path}")
    print(f"Output path: {args.model_path}")

    # Create dataset
    dataset = SimpleVideoScene(args, args.source_path)

    # Create pipeline
    pipe = pipeline_params.setup(args, dataset)

    # Start training
    training_loop(dataset, args, pipe, optimization_params)

if __name__ == "__main__":
    main()