#!/usr/bin/env python3
"""
Video-based training script for 3DGS
Based on the original train.py but adapted for video frames
"""
import os
import sys
import json
import cv2
import torch
from pathlib import Path
from tqdm import tqdm

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from arguments import ModelParams, PipelineParams, OptimizationParams
from utils.general_utils import safe_state, get_expon_lr_func
from scene import Scene, GaussianModel
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render
import network_gui

class VideoScene(Scene):
    """Scene class for video frames"""
    def __init__(self, args, source_path=None, verbose=True):
        self.source_path = source_path
        self.scene_dir = Path(source_path)
        self.frames_dir = self.scene_dir.parent / "frames"
        self.sh_degree = args.sh_degree
        self.white_background = args.white_background
        self.evaluated_once = False

        if verbose:
            print("Loading video scene...")

        # Load scene configuration
        self.scene_file = self.scene_dir.parent / "scenes" / "scene.json"
        if not self.scene_file.exists():
            raise FileNotFoundError(f"No scene file found at {self.scene_file}")

        with open(self.scene_file, 'r') as f:
            self.scene_data = json.load(f)

        self.frames = self.scene_data["frames"]
        print(f"Loaded {len(self.frames)} frames")

        # Camera parameters
        self.camera = {
            "FovX": 60,
            "FovY": 60,
            "width": self.scene_data["w"],
            "height": self.scene_data["h"],
            "fl_x": self.scene_data["fl_x"],
            "fl_y": self.scene_data["fl_y"],
            "cx": self.scene_data["cx"],
            "cy": self.scene_data["cy"],
            "model": self.scene_data["camera_model"]
        }

    def getTrainCameras(self, scale=1.0):
        """Get training cameras with simple camera path"""
        cameras = []
        bg_color = None

        # Load camera intrinsics
        w = int(self.camera["width"] * scale)
        h = int(self.camera["height"] * scale)
        fl_x = self.camera["fl_x"] * scale
        fl_y = self.camera["fl_y"] * scale
        cx = self.camera["cx"] * scale
        cy = self.camera["cy"] * scale

        for i, frame in enumerate(self.frames):
            # Create camera object
            camera = {
                'uid': i,
                'image_path': frame["file_path"],
                'width': w,
                'height': h,
                'fl_x': fl_x,
                'fl_y': fl_y,
                'cx': cx,
                'cy': cy,
                'FovX': self.camera["FovX"],
                'FovY': self.camera["FovY"],
                'model': self.camera["model"]
            }

            # For simplicity, use identity rotation and fixed translation
            # In real usage, you'd get these from COLMAP
            camera['rotation'] = torch.eye(3)
            camera['translation'] = torch.tensor([0, 0, 2.0])

            cameras.append(camera)

        return cameras, bg_color

    def getTestCameras(self, scale=1.0):
        """Same as training cameras for now"""
        return self.getTrainCameras(scale)

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    """Training loop adapted for video"""

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)

    # Create Gaussian model
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    gaussians.training_setup(opt)

    # Create optimizer
    if opt.optimizer_type == "Adam":
        optimizer = torch.optim.Adam(
            gaussians.get_param_groups(),
            lr=opt.learning_rate
        )
    else:
        raise NotImplementedError(f"Optimizer type {opt.optimizer_type} not implemented")

    # Load training images
    train_cameras, _ = dataset.getTrainCameras(pipe.resolution)

    print(f"Starting training for {opt.iterations} iterations...")

    # Training iterations
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training")

    for iteration in progress_bar:
        # Select a random camera
        idx = torch.randint(0, len(train_cameras), (1,)).item()
        camera = train_cameras[idx]

        # Load image (on-the-fly for memory efficiency)
        image_path = camera['image_path']
        image = cv2.imread(image_path)
        image = cv2.resize(image, (camera['width'], camera['height']))
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0

        # Render image
        render_pkg = render(
            camera,
            gaussians,
            pipe,
            bg_color=0 if dataset.white_background else None
        )

        # Calculate loss
        pred_image = render_pkg["render"]
        l1 = l1_loss(pred_image, image)

        # SSIM loss
        if torch.__version__ >= "1.7.0":
            ssim_value = ssim(pred_image, image)
            ssim_loss = (1.0 - ssim_value.mean()) * 0.2
            loss = l1 + ssim_loss
        else:
            loss = l1

        # Backward pass
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Update progress bar
        progress_bar.set_postfix({
            'loss': loss.item(),
            'l1': l1.item()
        })

        # Save checkpoint periodically
        if iteration > 0 and iteration % 1000 == 0:
            print(f"Saving checkpoint at iteration {iteration}")
            save_path = Path(opt.model_path) / f"iteration_{iteration}.ckpt"
            torch.save({
                'iteration': iteration,
                'gaussians': gaussians.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, save_path)

    # Final save
    final_path = Path(opt.model_path) / "point_cloud"
    final_path.mkdir(parents=True, exist_ok=True)

    # Save as PLY
    gaussians.save_ply(final_path)
    print(f"Final model saved as PLY in {final_path}")

    return iteration

def prepare_output_and_logger(dataset):
    """Prepare output directory and logger"""
    os.makedirs(dataset.model_path, exist_ok=True)

    # Setup tensorboard
    if not hasattr(prepare_output_and_logger, "tensorboard_available"):
        try:
            from torch.utils.tensorboard import SummaryWriter
            prepare_output_and_logger.writer = SummaryWriter(log_dir=os.path.join(dataset.model_path, "runs"))
            prepare_output_and_logger.tensorboard_available = True
        except:
            prepare_output_and_logger.tensorboard_available = False

    return None

def main():
    # Parse arguments
    parser = ArgumentParser(description="Video-based 3DGS training")
    model_params = ModelParams(parser)
    pipeline_params = PipelineParams(parser)
    optimization_params = OptimizationParams(parser)

    args = parser.parse_args()

    # Update for video
    args.source_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    args.model_path = os.path.join(args.source_path, "output", "video_gaussians")

    print(f"Source path: {args.source_path}")
    print(f"Output path: {args.model_path}")

    # Create scene
    dataset = VideoScene(args, args.source_path)

    # Create pipeline
    pipe = pipeline_params.setup(args, dataset)

    # Start training
    training(
        dataset=dataset,
        opt=args,
        pipe=pipe,
        testing_iterations=7000,
        saving_iterations=7000,
        checkpoint_iterations=10000,
        checkpoint=None,
        debug_from=None
    )

if __name__ == "__main__":
    main()