"""Process full video with WiLoR hand keypoint extraction"""
import os
import sys
import types

# Set environment to allow older PyTorch model loading
os.environ['TORCH_WEIGHTS_ONLY_LOAD'] = '0'

# Mock pyrender to avoid OpenGL dependency on Mac
pyrender_mock = types.ModuleType('pyrender')
pyrender_mock.Mesh = lambda *args, **kwargs: None
pyrender_mock.Scene = lambda *args, **kwargs: None
pyrender_mock.OffscreenRenderer = lambda *args, **kwargs: None
pyrender_mock.RenderFlags = types.SimpleNamespace(RGBA=0, SHADOWS_DIRECTIONAL=0, SKIP_CULL_FACES=0)
pyrender_mock.DirectionalLight = lambda *args, **kwargs: None
pyrender_mock.PerspectiveCamera = lambda *args, **kwargs: None
pyrender_mock.Node = lambda *args, **kwargs: None
pyrender_mock.IntrinsicsCamera = lambda *args, **kwargs: None
pyrender_mock.Primitive = lambda *args, **kwargs: None
pyrender_mock.Viewer = lambda *args, **kwargs: None
sys.modules['pyrender'] = pyrender_mock

trimesh_mock = types.ModuleType('trimesh')
trimesh_mock.Trimesh = lambda *args, **kwargs: types.SimpleNamespace(export=lambda x: None)
sys.modules['trimesh'] = trimesh_mock

import torch
import cv2
import numpy as np
import csv
from pathlib import Path
from tqdm import tqdm

from wilor.models.wilor import WiLoR
from wilor.datasets.vitdet_dataset import ViTDetDataset
import yaml
from yacs.config import CfgNode as CN

# Monkey patch torch.load to use weights_only=False before importing ultralytics
original_torch_load = torch.load
def patched_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return original_torch_load(*args, **kwargs)
torch.load = patched_torch_load

from ultralytics import YOLO

# Paths
VIDEO_PATH = "/Users/anyasingh/samfinal/samsbody/HANDS/battery/battery_5sec.mp4"
OUTPUT_CSV = "/Users/anyasingh/samfinal/samsbody/HANDS/battery/video_keypoints.csv"
OUTPUT_VIDEO = "/Users/anyasingh/samfinal/samsbody/HANDS/battery/battery_5sec_annotated.mp4"

# Joint names for CSV header
JOINT_NAMES = [
    'wrist', 'thumb_cmc', 'thumb_mcp', 'thumb_ip', 'thumb_tip',
    'index_mcp', 'index_pip', 'index_dip', 'index_tip',
    'middle_mcp', 'middle_pip', 'middle_dip', 'middle_tip',
    'ring_mcp', 'ring_pip', 'ring_dip', 'ring_tip',
    'pinky_mcp', 'pinky_pip', 'pinky_dip', 'pinky_tip'
]

# Skeleton connections for visualization
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),      # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),      # index
    (0, 9), (9, 10), (10, 11), (11, 12), # middle
    (0, 13), (13, 14), (14, 15), (15, 16), # ring
    (0, 17), (17, 18), (18, 19), (19, 20)  # pinky
]

COLORS = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 0, 255)]


def load_wilor_cpu(checkpoint_path, cfg_path):
    """Load WiLoR model for CPU inference"""
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(cfg_path)))
    mano_data_dir = os.path.join(base_dir, 'mano_data')
    cfg['MANO']['DATA_DIR'] = mano_data_dir
    cfg['MANO']['MODEL_PATH'] = os.path.join(mano_data_dir, 'mano')
    cfg['MANO']['MEAN_PARAMS'] = os.path.join(mano_data_dir, 'mano_mean_params.npz')
    cfg['MODEL']['BACKBONE']['PRETRAINED_WEIGHTS'] = None
    model_cfg = CN(cfg)
    model = WiLoR(model_cfg)
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    if 'state_dict' in ckpt:
        state_dict = {k.replace('model.', ''): v for k, v in ckpt['state_dict'].items()}
    else:
        state_dict = ckpt
    model.load_state_dict(state_dict, strict=False)
    return model, model_cfg


def cam_crop_to_full(pred_cam, box_center, box_size, img_size, focal_length):
    """Convert crop camera to full image camera translation"""
    s, tx, ty = pred_cam[0], pred_cam[1], pred_cam[2]
    tz = 2 * focal_length / (box_size * s + 1e-9)
    cx, cy = box_center
    img_w, img_h = img_size
    tx_full = tx + (2 * cx - img_w) / (s * box_size + 1e-9)
    ty_full = ty + (2 * cy - img_h) / (s * box_size + 1e-9)
    return np.array([tx_full, ty_full, tz])


def project_to_2d(joints_3d, cam_t, scaled_focal, img_size):
    """Project 3D joints to 2D image coordinates"""
    points = joints_3d + cam_t
    points_2d = points[:, :2] / points[:, 2:3]
    cx, cy = img_size[0] / 2, img_size[1] / 2
    points_2d[:, 0] = points_2d[:, 0] * scaled_focal + cx
    points_2d[:, 1] = points_2d[:, 1] * scaled_focal + cy
    return points_2d


def draw_hand_skeleton(frame, joints_2d):
    """Draw hand skeleton on frame"""
    for idx, (i, j) in enumerate(CONNECTIONS):
        color = COLORS[idx // 4]
        pt1 = tuple(joints_2d[i].astype(int))
        pt2 = tuple(joints_2d[j].astype(int))
        cv2.line(frame, pt1, pt2, color, 4)

    for idx, pt in enumerate(joints_2d):
        x, y = int(pt[0]), int(pt[1])
        color = COLORS[min(idx // 4, 4)] if idx > 0 else (255, 255, 255)
        cv2.circle(frame, (x, y), 8, color, -1)
        cv2.circle(frame, (x, y), 8, (0, 0, 0), 2)


def build_csv_header():
    """Build CSV header with all column names"""
    header = ['frame', 'hand_id', 'is_right']
    # 3D coordinates
    for joint in JOINT_NAMES:
        header.extend([f'{joint}_x', f'{joint}_y', f'{joint}_z'])
    # 2D coordinates
    for joint in JOINT_NAMES:
        header.extend([f'{joint}_2d_x', f'{joint}_2d_y'])
    return header


def build_csv_row(frame_idx, hand_id, is_right, joints_3d, joints_2d):
    """Build CSV row for a single hand"""
    row = [frame_idx, hand_id, int(is_right)]
    # 3D coordinates
    for j in range(21):
        row.extend([joints_3d[j, 0], joints_3d[j, 1], joints_3d[j, 2]])
    # 2D coordinates
    for j in range(21):
        row.extend([joints_2d[j, 0], joints_2d[j, 1]])
    return row


def main():
    print("=" * 60)
    print("WiLoR Video Processing")
    print("=" * 60)

    # Load models once
    print("\nLoading WiLoR model...")
    model, model_cfg = load_wilor_cpu(
        './pretrained_models/wilor_final.ckpt',
        './pretrained_models/model_config.yaml'
    )
    model.eval()

    print("Loading hand detector...")
    detector = YOLO('./pretrained_models/detector.pt')

    # Open video
    print(f"\nOpening video: {VIDEO_PATH}")
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("Error: Could not open video")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video: {width}x{height} @ {fps:.1f}fps, {total_frames} frames")

    # Compute scaled focal length
    FOCAL_LENGTH = model_cfg.EXTRA.FOCAL_LENGTH
    IMAGE_SIZE = model_cfg.MODEL.IMAGE_SIZE
    scaled_focal = FOCAL_LENGTH / IMAGE_SIZE * max(width, height)

    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    # Setup CSV writer
    csv_file = open(OUTPUT_CSV, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(build_csv_header())

    print(f"\nProcessing {total_frames} frames...")
    print(f"Output CSV: {OUTPUT_CSV}")
    print(f"Output video: {OUTPUT_VIDEO}")
    print()

    frames_with_hands = 0
    total_hands = 0

    for frame_idx in tqdm(range(total_frames), desc="Processing"):
        ret, frame = cap.read()
        if not ret:
            break

        # Detect hands
        detections = detector(frame, conf=0.3, verbose=False)[0]
        bboxes = []
        is_right_list = []

        for det in detections:
            bbox = det.boxes.data.cpu().detach().squeeze().numpy()
            if bbox.ndim == 0:
                continue
            is_right_list.append(det.boxes.cls.cpu().detach().squeeze().item())
            bboxes.append(bbox[:4].tolist())

        if len(bboxes) == 0:
            writer.write(frame)
            continue

        frames_with_hands += 1
        boxes = np.stack(bboxes)
        right = np.stack(is_right_list)

        # Run WiLoR
        dataset = ViTDetDataset(model_cfg, frame, boxes, right, rescale_factor=2.0)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

        hand_id = 0
        for batch in dataloader:
            with torch.no_grad():
                out = model(batch)

            batch_size = batch['img'].shape[0]
            for n in range(batch_size):
                joints_3d = out['pred_keypoints_3d'][n].cpu().numpy()
                pred_cam = out['pred_cam'][n].cpu().numpy()
                is_right = batch['right'][n].cpu().numpy()
                box_center = batch['box_center'][n].cpu().numpy()
                box_size = float(batch['box_size'][n].cpu().numpy())

                # Apply flip
                multiplier = (2 * is_right - 1)
                joints_3d[:, 0] = multiplier * joints_3d[:, 0]
                pred_cam[1] = multiplier * pred_cam[1]

                # Convert to full image camera
                cam_t = cam_crop_to_full(pred_cam, box_center, box_size,
                                        (width, height), scaled_focal)

                # Project to 2D
                joints_2d = project_to_2d(joints_3d, cam_t, scaled_focal, (width, height))

                # Write CSV row
                csv_writer.writerow(build_csv_row(frame_idx, hand_id, is_right, joints_3d, joints_2d))

                # Draw skeleton
                draw_hand_skeleton(frame, joints_2d)

                hand_id += 1
                total_hands += 1

        writer.write(frame)

    # Cleanup
    cap.release()
    writer.release()
    csv_file.close()

    print()
    print("=" * 60)
    print("Processing complete!")
    print(f"  Frames processed: {total_frames}")
    print(f"  Frames with hands: {frames_with_hands}")
    print(f"  Total hand detections: {total_hands}")
    print(f"  CSV saved: {OUTPUT_CSV}")
    print(f"  Video saved: {OUTPUT_VIDEO}")
    print("=" * 60)


if __name__ == '__main__':
    main()
