"""
Run COLMAP SfM pipeline using pycolmap on extracted video frames.
Produces camera poses and sparse point cloud for 3DGS training.
"""
import os
import sys
import shutil
import pycolmap

def run_colmap_sfm(image_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    db_path = os.path.join(output_dir, "database.db")
    sparse_dir = os.path.join(output_dir, "sparse")
    os.makedirs(sparse_dir, exist_ok=True)

    # Remove old database if exists
    if os.path.exists(db_path):
        os.remove(db_path)

    print("=" * 60)
    print("Step 1: Feature Extraction")
    print("=" * 60)
    extraction_options = pycolmap.FeatureExtractionOptions()
    extraction_options.sift.max_num_features = 8192
    pycolmap.extract_features(
        database_path=db_path,
        image_path=image_dir,
        extraction_options=extraction_options,
    )
    print("Feature extraction done.")

    print("=" * 60)
    print("Step 2: Feature Matching (Sequential)")
    print("=" * 60)
    pycolmap.match_sequential(
        database_path=db_path,
        matching_options=pycolmap.SiftMatchingOptions(),
        pairing_options=pycolmap.SequentialPairingOptions(
            overlap=10,
            loop_detection=False,
        ),
    )
    print("Feature matching done.")

    print("=" * 60)
    print("Step 3: Incremental Mapping (SfM)")
    print("=" * 60)
    reconstructions = pycolmap.incremental_mapping(
        database_path=db_path,
        image_path=image_dir,
        output_path=sparse_dir,
        options=pycolmap.IncrementalPipelineOptions(
            min_num_matches=15,
        ),
    )

    if not reconstructions:
        print("ERROR: No reconstruction found!")
        sys.exit(1)

    # Find the largest reconstruction
    best_idx = max(reconstructions, key=lambda k: reconstructions[k].num_reg_images())
    best_recon = reconstructions[best_idx]

    print(f"\nBest reconstruction: {best_idx}")
    print(f"  Registered images: {best_recon.num_reg_images()}/{len(os.listdir(image_dir))}")
    print(f"  3D points: {best_recon.num_points3D()}")
    print(f"  Cameras: {best_recon.num_cameras()}")

    # Save the best reconstruction as model 0
    best_sparse_dir = os.path.join(sparse_dir, "0")
    os.makedirs(best_sparse_dir, exist_ok=True)
    best_recon.write(best_sparse_dir)
    print(f"\nSparse model saved to: {best_sparse_dir}")

    return best_sparse_dir


if __name__ == "__main__":
    base_dir = "/home/siton02/md0/crf/gspjwp"
    image_dir = os.path.join(base_dir, "frames")
    output_dir = os.path.join(base_dir, "colmap_output")

    run_colmap_sfm(image_dir, output_dir)
