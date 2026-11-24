"""Keep native timm forwards, including DINOv3's rotary position arguments."""

import os
import types
from contextlib import contextmanager
from pathlib import Path

import timm
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from torch.nn import functional as F
from timm.models.eva import Eva
from timm.models.vision_transformer import VisionTransformer


def load_model(config, *, depth=None, load_weights=True):
    name = config["model"]
    weights = config.get("weights")
    revision = config.get("revision")
    hub = timm.get_pretrained_cfg(name).hf_hub_id
    if load_weights and not weights:
        if not revision or not hub:
            raise ValueError("Set weights to a local checkpoint or pin a timm Hub revision.")
        weights = hf_hub_download(hub, "model.safetensors", revision=revision)
    kwargs = {"dynamic_img_size": True}
    if depth is not None:
        kwargs["depth"] = depth
    overlay = None
    if load_weights:
        # Keep symlinks such as Hugging Face cache snapshots: timm picks the loader by suffix.
        path = Path(os.path.abspath(weights))
        if not path.is_file():
            raise FileNotFoundError(f"Weights not found: {path}")
        overlay = {"file": str(path), "custom_load": path.suffix == ".npz"}
    model = timm.create_model(
        name,
        pretrained=load_weights,
        pretrained_cfg_overlay=overlay,
        **kwargs,
    )
    if not isinstance(model, (VisionTransformer, Eva)):
        raise TypeError(f"Unsupported timm backbone: {type(model).__name__}")
    if "dinov2" in name:
        # DINOv2's hub models resize with a 0.1 offset and no antialiasing; its register models
        # use antialiasing without the offset.
        model.dinov2_resize = (0.0, True) if "reg" in name else (0.1, False)
        model._pos_embed = types.MethodType(dinov2_pos_embed, model)
    return model


def build_student(config, teacher, blocks):
    """Assemble a student from the selected blocks and the teacher stem and head."""
    student = load_model(config, depth=len(blocks), load_weights=False)
    backbone_state = {
        name: value for name, value in teacher.state_dict().items()
        if not name.startswith("blocks.")
    }
    missing, unexpected = student.load_state_dict(backbone_state, strict=False)
    if unexpected or any(not name.startswith("blocks.") for name in missing):
        raise RuntimeError(f"Incompatible teacher and student state: {missing}, {unexpected}")
    student.blocks = nn.ModuleList(blocks) if isinstance(student.blocks, nn.ModuleList) else blocks
    student.requires_grad_(True)
    student.get_classifier().requires_grad_(False)
    return student

def dinov2_pos_embed(self, x):
    """timm's _pos_embed, but resizing the position grid as DINOv2's interpolate_pos_encoding does.

    The released DINOv2 weights carry a 37x37 grid for 518 pixels. timm resizes it to other inputs
    with antialiasing, which gives different features from the official models at 224 pixels.
    """
    batch, height, width, channels = x.shape
    x = x.view(batch, -1, channels)
    pos_embed = self.pos_embed
    grid = tuple(self.patch_embed.grid_size)
    if (height, width) != grid:
        # timm folds the class token's position into cls_token when the grid covers only patches.
        prefix = 0 if self.no_embed_class else self.num_prefix_tokens
        offset, antialias = self.dinov2_resize
        patches = pos_embed[:, prefix:].float().reshape(1, *grid, channels).permute(0, 3, 1, 2)
        if offset:
            size = {"scale_factor": ((height + offset) / grid[0], (width + offset) / grid[1])}
        else:
            size = {"size": (height, width)}
        patches = F.interpolate(patches, mode="bicubic", antialias=antialias, **size)
        if patches.shape[-2:] != (height, width):
            raise RuntimeError(f"Resized the position grid to {tuple(patches.shape[-2:])}, not {(height, width)}.")
        patches = patches.permute(0, 2, 3, 1).reshape(1, -1, channels)
        pos_embed = torch.cat([pos_embed[:, :prefix].float(), patches], dim=1).to(pos_embed.dtype)

    tokens = [token.expand(batch, -1, -1) for token in (self.cls_token, self.reg_token) if token is not None]
    if self.no_embed_class:
        x = torch.cat([*tokens, x + pos_embed], dim=1)
    else:
        x = torch.cat([*tokens, x], dim=1) + pos_embed
    return self.pos_drop(x)


@contextmanager
def capture_blocks(model, indices, *, inputs=False):
    """Capture exact tensors and keyword arguments at selected block boundaries."""
    values = {}
    handles = []

    def capture_input(index):
        def hook(module, args, kwargs):
            values[index] = (args, kwargs)
        return hook

    def capture_output(index):
        def hook(module, args, output):
            values[index] = output
        return hook

    try:
        for index in dict.fromkeys(indices):
            block = model.blocks[index]
            if inputs:
                handles.append(block.register_forward_pre_hook(capture_input(index), with_kwargs=True))
            else:
                handles.append(block.register_forward_hook(capture_output(index)))
        yield values
    finally:
        for handle in handles:
            handle.remove()


class ScaledBranch(nn.Module):
    """Scale the output of a residual branch's final linear projection."""

    def __init__(self, projection):
        super().__init__()
        self.projection = projection
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, inputs):
        return self.projection(inputs) * self.gain

    @torch.no_grad()
    def fold(self):
        self.projection.weight.mul_(self.gain)
        if self.projection.bias is not None:
            self.projection.bias.mul_(self.gain)
        return self.projection


def set_layer_scale(model, *, fold=False):
    # The native LayerScale (if present) is linear and commutes with the new scalar.
    for block in model.blocks:
        for branch, name in ((block.attn, "proj"), (block.mlp, "fc2")):
            projection = getattr(branch, name)
            setattr(branch, name, projection.fold() if fold else ScaledBranch(projection))
