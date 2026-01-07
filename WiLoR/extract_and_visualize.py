"""Extract and visualize WiLoR keypoints correctly"""
import os
import sys
import types

# Mock pyrender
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
import json
from pathlib import Path

from wilor.models.wilor import WiLoR
from wilor.utils import recursive_to
from wilor.datasets.vitdet_dataset import ViTDetDataset
from ultralytics import YOLO
import yaml
from yacs.config import CfgNode as CN

def load_wilor_cpu(checkpoint_path, cfg_path):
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
    """Convert crop camera to full image camera translation - from WiLoR utils"""
    s, tx, ty = pred_cam[0], pred_cam[1], pred_cam[2]
    tz = 2 * focal_length / (box_size * s + 1e-9)
    cx, cy = box_center
    img_w, img_h = img_size
    tx_full = tx + (2 * cx - img_w) / (s * box_size + 1e-9)
    ty_full = ty + (2 * cy - img_h) / (s * box_size + 1e-9)
    return np.array([tx_full, ty_full, tz])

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
    img_h, img_w = img_cv2.shape[:2]
    print(f"Image size: {img_w}x{img_h}")
    
    # Detect hands
    detections = detector(img_cv2, conf=0.3, verbose=False)[0]
    bboxes = []
    is_right_list = []
    
    for det in detections:
        bbox = det.boxes.data.cpu().detach().squeeze().numpy()
        is_right_list.append(det.boxes.cls.cpu().detach().squeeze().item())
        bboxes.append(bbox[:4].tolist())
    
    print(f"Detected {len(bboxes)} hands")
    if len(bboxes) == 0:
        print("No hands detected!")
        return
    
    boxes = np.stack(bboxes)
    right = np.stack(is_right_list)
    
    dataset = ViTDetDataset(model_cfg, img_cv2, boxes, right, rescale_factor=2.0)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
    
    # Config values
    FOCAL_LENGTH = model_cfg.EXTRA.FOCAL_LENGTH
    IMAGE_SIZE = model_cfg.MODEL.IMAGE_SIZE
    scaled_focal = FOCAL_LENGTH / IMAGE_SIZE * max(img_w, img_h)
    print(f"Focal length: {FOCAL_LENGTH}, scaled: {scaled_focal}")
    
    all_joints_2d = []
    all_is_right = []
    
    for batch in dataloader:
        with torch.no_grad():
            out = model(batch)
        
        batch_size = batch['img'].shape[0]
        for n in range(batch_size):
            joints_3d = out['pred_keypoints_3d'][n].cpu().numpy()
            pred_cam = out['pred_cam'][n].cpu().numpy()
            is_right = batch['right'][n].cpu().numpy()
            box_center = batch['box_center'][n].cpu().numpy()
            box_size = batch['box_size'][n].cpu().numpy()
            
            # Apply flip: (2*is_right - 1) for both joints and camera
            # This matches WiLoR demo.py exactly
            multiplier = (2 * is_right - 1)
            joints_3d[:, 0] = multiplier * joints_3d[:, 0]
            pred_cam[1] = multiplier * pred_cam[1]
            
            # Convert to full image camera
            cam_t = cam_crop_to_full(pred_cam, box_center, float(box_size), 
                                     (img_w, img_h), scaled_focal)
            
            print(f"\nHand {n} ({'Right' if is_right else 'Left'}):")
            print(f"  box_center: {box_center}")
            print(f"  cam_t: {cam_t}")
            
            # Project to 2D
            points = joints_3d + cam_t
            points_2d = points[:, :2] / points[:, 2:3]
            cx, cy = img_w / 2, img_h / 2
            points_2d[:, 0] = points_2d[:, 0] * scaled_focal + cx
            points_2d[:, 1] = points_2d[:, 1] * scaled_focal + cy
            
            print(f"  Wrist 2D: {points_2d[0]}")
            
            all_joints_2d.append(points_2d)
            all_is_right.append(is_right)
    
    # Draw on image
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),      # thumb
        (0, 5), (5, 6), (6, 7), (7, 8),      # index
        (0, 9), (9, 10), (10, 11), (11, 12), # middle
        (0, 13), (13, 14), (14, 15), (15, 16), # ring
        (0, 17), (17, 18), (18, 19), (19, 20)  # pinky
    ]
    
    colors = [(0,0,255), (0,165,255), (0,255,255), (0,255,0), (255,0,255)]
    
    for joints_2d, is_right in zip(all_joints_2d, all_is_right):
        for idx, (i, j) in enumerate(connections):
            color = colors[idx // 4]
            pt1 = tuple(joints_2d[i].astype(int))
            pt2 = tuple(joints_2d[j].astype(int))
            cv2.line(img_cv2, pt1, pt2, color, 4)
        
        for idx, pt in enumerate(joints_2d):
            x, y = int(pt[0]), int(pt[1])
            color = colors[min(idx // 4, 4)] if idx > 0 else (255, 255, 255)
            cv2.circle(img_cv2, (x, y), 10, color, -1)
            cv2.circle(img_cv2, (x, y), 10, (0, 0, 0), 2)
    
    output_path = '../wilor_overlay_fixed.png'
    cv2.imwrite(output_path, img_cv2)
    print(f"\nSaved to {output_path}")

if __name__ == '__main__':
    main()
