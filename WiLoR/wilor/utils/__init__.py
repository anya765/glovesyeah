import torch
from typing import Any

# Lazy imports for renderers to avoid OpenGL dependency issues on macOS
# These will be imported on-demand when actually needed
def _get_renderer():
    from .renderer import Renderer
    return Renderer

def _get_mesh_renderer():
    from .mesh_renderer import MeshRenderer
    return MeshRenderer

def _get_skeleton_renderer():
    from .skeleton_renderer import SkeletonRenderer
    return SkeletonRenderer

# Create lazy-loading properties
class _LazyLoader:
    @property
    def Renderer(self):
        return _get_renderer()

    @property
    def MeshRenderer(self):
        return _get_mesh_renderer()

    @property
    def SkeletonRenderer(self):
        return _get_skeleton_renderer()

_lazy = _LazyLoader()

# Export for backward compatibility when explicitly importing renderers
def __getattr__(name):
    if name == 'Renderer':
        return _get_renderer()
    elif name == 'MeshRenderer':
        return _get_mesh_renderer()
    elif name == 'SkeletonRenderer':
        return _get_skeleton_renderer()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

from .pose_utils import eval_pose, Evaluator

def recursive_to(x: Any, target: torch.device):
    """
    Recursively transfer a batch of data to the target device
    Args:
        x (Any): Batch of data.
        target (torch.device): Target device.
    Returns:
        Batch of data where all tensors are transfered to the target device.
    """
    if isinstance(x, dict):
        return {k: recursive_to(v, target) for k, v in x.items()}
    elif isinstance(x, torch.Tensor):
        return x.to(target)
    elif isinstance(x, list):
        return [recursive_to(i, target) for i in x]
    else:
        return x
