"""Extract hand keypoints without rendering (Mac CPU compatible)"""
import os
import sys
import types

# Create dummy pyrender module to avoid import errors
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

# Also mock trimesh
trimesh_mock = types.ModuleType('trimesh')
trimesh_mock.Trimesh = lambda *args, **kwargs: types.SimpleNamespace(export=lambda x: None)
sys.modules['trimesh'] = trimesh_mock

import torch
import cv2
import numpy as np
import json
from pathlib import Path

from wilor.models.wilor import WiLoR
from wilor.utils import recursive_to
from wilor.datasets.vitdet_dataset import ViTDetDataset
from ultralytics import YOLO
import yaml

def load_wilor_cpu(checkpoint_path, cfg_path):
    """Load WiLoR model for CPU"""
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)

    # Resolve MANO paths (they use ${MANO.DATA_DIR} template)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(cfg_path)))
    mano_data_dir = os.path.join(base_dir, 'mano_data')
    cfg['MANO']['DATA_DIR'] = mano_data_dir
    cfg['MANO']['MODEL_PATH'] = os.path.join(mano_data_dir, 'mano')
    cfg['MANO']['MEAN_PARAMS'] = os.path.join(mano_data_dir, 'mano_mean_params.npz')

    # Skip backbone pretrained weights (will load from full checkpoint)
    cfg['MODEL']['BACKBONE']['PRETRAINED_WEIGHTS'] = None

    # Create config object
    from yacs.config import CfgNode as CN
    model_cfg = CN(cfg)

    model = WiLoR(model_cfg)

    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    if 'state_dict' in ckpt:
        state_dict = {k.replace('model.', ''): v for k, v in ckpt['state_dict'].items()}
    else:
        state_dict = ckpt
    model.load_state_dict(state_dict, strict=False)

    return model, model_cfg

def main():
    img_path = 'test_input/test_frame.png'

    print("Loading WiLoR model...")
    model, model_cfg = load_wilor_cpu(
        './pretrained_models/wilor_final.ckpt',
        './pretrained_models/model_config.yaml'
    )
    model.eval()

    print("Loading hand detector...")
    detector = YOLO('./pretrained_models/detector.pt')

    print(f"Processing {img_path}...")
    img_cv2 = cv2.imread(img_path)

    # Detect hands
    detections = detector(img_cv2, conf=0.3, verbose=False)[0]
    bboxes = []
    is_right = []

    for det in detections:
        bbox = det.boxes.data.cpu().detach().squeeze().numpy()
        is_right.append(det.boxes.cls.cpu().detach().squeeze().item())
        bboxes.append(bbox[:4].tolist())

    print(f"Detected {len(bboxes)} hands")

    if len(bboxes) == 0:
        print("No hands detected!")
        return

    boxes = np.stack(bboxes)
    right = np.stack(is_right)

    dataset = ViTDetDataset(model_cfg, img_cv2, boxes, right, rescale_factor=2.0)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

    all_results = []

    for batch in dataloader:
        with torch.no_grad():
            out = model(batch)

        batch_size = batch['img'].shape[0]
        for n in range(batch_size):
            # Get 3D keypoints (21 joints)
            joints_3d = out['pred_keypoints_3d'][n].cpu().numpy()
            # Get vertices (778 points)
            verts = out['pred_vertices'][n].cpu().numpy()
            # Get MANO params
            pred_cam = out['pred_cam'][n].cpu().numpy()

            is_right_hand = batch['right'][n].cpu().numpy()
            box_center = batch['box_center'][n].cpu().numpy()
            box_size = batch['box_size'][n].cpu().numpy()

            # Flip x for right hand
            if is_right_hand:
                joints_3d[:, 0] = -joints_3d[:, 0]
                verts[:, 0] = -verts[:, 0]

            result = {
                'hand_id': n,
                'is_right': bool(is_right_hand),
                'box_center': box_center.tolist(),
                'box_size': float(box_size),
                'joints_3d': joints_3d.tolist(),  # 21x3
                'pred_cam': pred_cam.tolist(),
                'num_vertices': len(verts)
            }
            all_results.append(result)

            print(f"\nHand {n} ({'Right' if is_right_hand else 'Left'}):")
            print(f"  Box center: {box_center}")
            print(f"  3D Joints shape: {joints_3d.shape}")

            # Print fingertip positions
            joint_names = ['wrist', 'thumb_cmc', 'thumb_mcp', 'thumb_ip', 'thumb_tip',
                          'index_mcp', 'index_pip', 'index_dip', 'index_tip',
                          'middle_mcp', 'middle_pip', 'middle_dip', 'middle_tip',
                          'ring_mcp', 'ring_pip', 'ring_dip', 'ring_tip',
                          'pinky_mcp', 'pinky_pip', 'pinky_dip', 'pinky_tip']

            tips = [0, 4, 8, 12, 16, 20]  # wrist + fingertips
            for i in tips:
                print(f"  {joint_names[i]}: {joints_3d[i]}")

    # Save results
    output_path = 'test_output/keypoints.json'
    os.makedirs('test_output', exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved keypoints to {output_path}")

if __name__ == '__main__':
    main()
