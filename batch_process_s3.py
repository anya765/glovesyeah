#!/usr/bin/env python3
"""
Batch process videos from S3 with glove tracking pipeline.
Distributes videos across multiple GPUs for parallel processing.

Usage:
    # On GPU 0 (of 5 total):
    python3 batch_process_s3.py --gpu-index 0 --total-gpus 5

    # On GPU 1:
    python3 batch_process_s3.py --gpu-index 1 --total-gpus 5

    # Process all on single GPU:
    python3 batch_process_s3.py --gpu-index 0 --total-gpus 1
"""

import os
import sys
import argparse
import subprocess
import time
from pathlib import Path


def read_video_list(list_file):
    """Read video list from file, filtering comments and empty lines."""
    videos = []
    with open(list_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                videos.append(line)
    return videos


def get_assigned_videos(videos, gpu_index, total_gpus):
    """Get videos assigned to this GPU using round-robin distribution."""
    return [v for i, v in enumerate(videos) if i % total_gpus == gpu_index]


def download_from_s3(s3_path, local_dir):
    """Download video from S3. Returns local path to video file."""
    os.makedirs(local_dir, exist_ok=True)

    # Get the base name for the output
    base_name = s3_path.rstrip('/').split('/')[-1]
    local_path = os.path.join(local_dir, base_name)

    # First, check if this is a folder or file in S3
    # Try to sync the folder first (handles both cases)
    print(f"Downloading from S3: {s3_path}")

    # Use aws s3 sync to download
    cmd = ['aws', 's3', 'sync', s3_path, local_path]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        # Try as a single file
        cmd = ['aws', 's3', 'cp', s3_path, local_path]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"Error downloading {s3_path}: {result.stderr}")
            return None

    # Find the video file (mp4, mov, etc.)
    if os.path.isdir(local_path):
        for ext in ['.mp4', '.MP4', '.mov', '.MOV', '.avi', '.AVI']:
            for f in Path(local_path).rglob(f'*{ext}'):
                return str(f)
        # If no video found, return the directory
        return local_path
    else:
        return local_path


def process_video(video_path, output_dir, smooth=0.7, egocentric=False):
    """Process a single video with the glove pipeline."""
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        return None

    os.makedirs(output_dir, exist_ok=True)

    # Generate output filename
    base_name = Path(video_path).stem
    output_path = os.path.join(output_dir, f"{base_name}_hands.mp4")

    # Build command
    cmd = [
        'python3', 'run_sam3_wilor_skinify.py',
        '--input', video_path,
        '--output', output_path,
        '--smooth', str(smooth)
    ]

    if egocentric:
        cmd.append('--egocentric')

    print(f"\nProcessing: {video_path}")
    print(f"Output: {output_path}")
    print(f"Command: {' '.join(cmd)}")

    start_time = time.time()
    result = subprocess.run(cmd, capture_output=False)
    elapsed = time.time() - start_time

    if result.returncode == 0:
        print(f"✓ Completed in {elapsed:.1f}s: {output_path}")
        return output_path
    else:
        print(f"✗ Failed: {video_path}")
        return None


def upload_to_s3(local_path, s3_output_base):
    """Upload processed video back to S3."""
    if not os.path.exists(local_path):
        return False

    filename = os.path.basename(local_path)
    s3_dest = f"{s3_output_base}/{filename}"

    print(f"Uploading to S3: {s3_dest}")
    cmd = ['aws', 's3', 'cp', local_path, s3_dest]
    result = subprocess.run(cmd, capture_output=True, text=True)

    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description='Batch process S3 videos with glove pipeline')
    parser.add_argument('--gpu-index', type=int, default=0, help='GPU index (0-based)')
    parser.add_argument('--total-gpus', type=int, default=1, help='Total number of GPUs')
    parser.add_argument('--video-list', type=str, default='s3_video_list.txt', help='Video list file')
    parser.add_argument('--download-dir', type=str, default='/workspace/videos', help='Local download directory')
    parser.add_argument('--output-dir', type=str, default='/workspace/outputs', help='Output directory')
    parser.add_argument('--smooth', type=float, default=0.7, help='EMA smoothing factor')
    parser.add_argument('--egocentric', action='store_true', help='Use egocentric mode (first-person)')
    parser.add_argument('--upload-to-s3', type=str, default=None, help='S3 path to upload results')
    parser.add_argument('--dry-run', action='store_true', help='Show what would be processed without running')
    args = parser.parse_args()

    # Read video list
    if not os.path.exists(args.video_list):
        print(f"Video list not found: {args.video_list}")
        sys.exit(1)

    all_videos = read_video_list(args.video_list)
    print(f"Total videos in list: {len(all_videos)}")

    # Get videos assigned to this GPU
    my_videos = get_assigned_videos(all_videos, args.gpu_index, args.total_gpus)
    print(f"GPU {args.gpu_index}/{args.total_gpus}: Assigned {len(my_videos)} videos")

    if args.dry_run:
        print("\n=== DRY RUN - Videos to process ===")
        for i, v in enumerate(my_videos):
            print(f"  {i+1}. {v}")
        return

    # Process each video
    results = {'success': [], 'failed': []}

    for i, s3_path in enumerate(my_videos):
        print(f"\n{'='*60}")
        print(f"Video {i+1}/{len(my_videos)}: {s3_path}")
        print('='*60)

        # Download from S3
        local_video = download_from_s3(s3_path, args.download_dir)
        if not local_video:
            results['failed'].append(s3_path)
            continue

        # Process video
        output_path = process_video(
            local_video,
            args.output_dir,
            smooth=args.smooth,
            egocentric=args.egocentric
        )

        if output_path:
            results['success'].append(output_path)

            # Upload all output files to S3 if requested
            if args.upload_to_s3:
                base_stem = Path(output_path).stem.replace('_hands', '')
                output_dir = os.path.dirname(output_path)

                # List of output files to upload
                outputs_to_upload = [
                    output_path,  # {base}_hands.mp4
                    output_path.replace('_hands.mp4', '_hands_skinified.mp4'),  # skinified
                    os.path.join(output_dir, f"{base_stem}_keypoints.csv"),  # CSV
                    os.path.join(output_dir, f"{base_stem}_scores.json"),  # JSON
                ]

                for out_file in outputs_to_upload:
                    if os.path.exists(out_file):
                        upload_to_s3(out_file, args.upload_to_s3)
        else:
            results['failed'].append(s3_path)

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print('='*60)
    print(f"GPU {args.gpu_index}: Processed {len(results['success'])}/{len(my_videos)} videos")
    print(f"  ✓ Success: {len(results['success'])}")
    print(f"  ✗ Failed: {len(results['failed'])}")

    if results['failed']:
        print("\nFailed videos:")
        for v in results['failed']:
            print(f"  - {v}")


if __name__ == '__main__':
    main()
