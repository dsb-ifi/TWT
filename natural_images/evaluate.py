"""Fit and score the DINOv2 and DINOv3 linear probes on frozen teachers and students.

The Python functions accept caller-provided loaders. Probe training and classification scoring
take batches whose first two fields are image and label tensors. ReaL scoring also needs sample
indices in the third field. Segmentation scoring takes lists of images and masks, as produced
by collate_lists, so images can keep their individual sizes. The CLI requires indexed glzn
shards of IN1k or ADE20k SceneParsing.
"""

import argparse
import json
import math
import os
import random
import tempfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torchvision import transforms

from . import distributed, glzn_data
from .backbones import capture_blocks, load_model
from .data import image_transform, loader

# Classification follows dinov2/eval/linear.py and dinov3/eval/linear.py. Segmentation follows
# DINOv2's ViT-B/14 ADE20k linear config and DINOv3's config-ade20k-linear-training.yaml.
LEARNING_RATES = (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1)
PROTOCOLS = {
    "dinov2": {
        "blocks": (1, 4), "avgpool": (False, True),
        "weight_decay": 1e-4, "schedule": "poly", "dropout": 0.0, "cat_max_ratio": 0.75,
    },
    "dinov3": {
        "blocks": (1,), "avgpool": (True,),
        "weight_decay": 1e-3, "schedule": "cosine", "dropout": 0.1, "cat_max_ratio": 0.75,
    },
}
# Input size, global batch and iterations of each protocol.
DEFAULTS = {
    "classify": {"size": 224, "batch_size": 1024, "iterations": 12_500},
    "segment": {"size": 512, "batch_size": 16, "iterations": 40_000},
}
SEGMENT_LR = 1e-3
SEGMENT_STRIDE = 341
WARMUP_ITERATIONS = 1500
WARMUP_RATIO = 1e-6
CLASSES = 150
IGNORE = -1


def classification_transform(size, *, train):
    bicubic = transforms.InterpolationMode.BICUBIC
    if train:
        steps = [transforms.RandomResizedCrop(size, interpolation=bicubic), transforms.RandomHorizontalFlip()]
    else:
        steps = [transforms.Resize(int(256 * size / 224), interpolation=bicubic), transforms.CenterCrop(size)]
    return transforms.Compose([
        *steps, transforms.ToTensor(), transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])


def rescale(image, short, resample):
    """Resize a PIL image so its shorter side is short, rounding the longer side to the nearest pixel."""
    scale = short / min(image.size)
    return image.resize(tuple(int(side * scale + 0.5) for side in image.size), resample)


def random_crop(image, labels, crop, cat_max_ratio):
    """Retry up to ten windows until no class covers cat_max_ratio of the labelled pixels."""
    height, width = labels.shape
    for _ in range(10):
        top = random.randint(0, max(height - crop, 0))
        left = random.randint(0, max(width - crop, 0))
        window = labels[top:top + crop, left:left + crop]
        if cat_max_ratio is None:
            break
        _, counts = np.unique(window[window != IGNORE], return_counts=True)
        if len(counts) > 1 and counts.max() / counts.sum() < cat_max_ratio:
            break
    return image[top:top + crop, left:left + crop], window


def dinov2_photometric(image):
    """DINOv2's (mmseg's) photometric distortion on a uint8 RGB array, using PIL's HSV conversion."""

    def convert(values, alpha=1.0, beta=0.0):
        return np.clip(values.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    def contrast(values):
        return convert(values, alpha=random.uniform(0.5, 1.5)) if random.randint(0, 1) else values

    if random.randint(0, 1):
        image = convert(image, beta=random.uniform(-32, 32))
    contrast_first = random.randint(0, 1)
    if contrast_first:
        image = contrast(image)
    if random.randint(0, 1):
        hsv = np.array(Image.fromarray(image).convert("HSV"))
        hsv[..., 1] = convert(hsv[..., 1], alpha=random.uniform(0.5, 1.5))
        image = np.array(Image.fromarray(hsv, "HSV").convert("RGB"))
    if random.randint(0, 1):
        # mmseg shifts hue by up to 18 of OpenCV's 180 steps; PIL's hue has 256 steps.
        hsv = np.array(Image.fromarray(image).convert("HSV"))
        shift = round(random.randint(-18, 17) * 256 / 180)
        hsv[..., 0] = (hsv[..., 0].astype(int) + shift) % 256
        image = np.array(Image.fromarray(hsv, "HSV").convert("RGB"))
    if not contrast_first:
        image = contrast(image)
    return image


def dinov3_photometric(image):
    """DINOv3's photometric distortion on a uint8 RGB array: mmseg's brightness and contrast steps,
    with saturation and hue from torchvision."""

    def convert(values, alpha=1.0, beta=0.0):
        return np.clip(values.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    def contrast(values):
        return convert(values, alpha=random.uniform(0.5, 1.5)) if random.randint(0, 1) else values

    def adjust(values, function, factor):
        tensor = function(torch.from_numpy(np.ascontiguousarray(values)).permute(2, 0, 1), factor)
        return tensor.permute(1, 2, 0).numpy()

    if random.randint(0, 1):
        image = convert(image, beta=random.uniform(-32, 32))
    contrast_first = random.randint(0, 1)
    if contrast_first:
        image = contrast(image)
    if random.randint(0, 1):
        image = adjust(image, transforms.functional.adjust_saturation, random.uniform(0.5, 1.5))
    if random.randint(0, 1):
        image = adjust(image, transforms.functional.adjust_hue, random.uniform(-0.5, 0.5))
    if not contrast_first:
        image = contrast(image)
    return image


PHOTOMETRIC = {"dinov2": dinov2_photometric, "dinov3": dinov3_photometric}


def normalize(image):
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255
    return transforms.functional.normalize(tensor, IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)


def labels(mask):
    """Shift ADE20k labels so 0, unlabelled, becomes IGNORE and the 150 classes start at 0."""
    values = torch.from_numpy(np.array(mask, dtype=np.int64)) - 1
    values[(values < 0) | (values >= CLASSES)] = IGNORE
    return values


class SegmentationTransform:
    """The protocol's ADE20k pipeline on an (image, mask) pair, with mask 0 unlabelled.

    Training rescales, crops, flips and distorts colours, then pads to a square crop.
    Evaluation rescales the image's shorter side to the crop size and keeps the mask at full size.
    """

    def __init__(self, protocol, crop, *, train):
        self.name = protocol
        self.protocol = PROTOCOLS[protocol]
        self.crop = crop
        self.train = train

    def __call__(self, image, mask):
        if not isinstance(mask, Image.Image):
            mask = Image.fromarray(np.asarray(mask))
        if not self.train:
            return normalize(np.array(rescale(image, self.crop, Image.BILINEAR))), labels(mask)
        short = int(self.crop * random.uniform(0.5, 2.0))
        image = np.array(rescale(image, short, Image.BILINEAR))
        target = labels(rescale(mask, short, Image.NEAREST)).numpy()
        image, target = random_crop(image, target, self.crop, self.protocol["cat_max_ratio"])
        if random.random() < 0.5:
            image, target = image[:, ::-1], target[:, ::-1]
        image = PHOTOMETRIC[self.name](np.ascontiguousarray(image))
        inputs = normalize(image)
        target = torch.from_numpy(np.ascontiguousarray(target))
        # Pad short crops at the bottom and right, with ignored labels.
        height, width = target.shape
        inputs = F.pad(inputs, (0, self.crop - width, 0, self.crop - height))
        target = F.pad(target, (0, self.crop - width, 0, self.crop - height), value=IGNORE)
        return inputs, target


def collate_lists(samples):
    """Keep each field as a list, for test images of different sizes."""
    return tuple(list(field) for field in zip(*samples))


def cycle(loader):
    for epoch in range(1_000_000):
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)
        yield from loader


def last_blocks(model, images, count, precision):
    """Normalised outputs of the last count blocks, as get_intermediate_layers returns them."""
    depth = len(model.blocks)
    if count > depth:
        raise ValueError(f"The protocol reads {count} blocks, but the backbone has {depth}.")
    indices = range(depth - count, depth)
    autocast = torch.autocast(images.device.type, dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    with torch.no_grad(), autocast, capture_blocks(model, indices) as outputs:
        model.forward_features(images)
        return [model.norm(outputs[index]).float() for index in indices]


class ClassificationProbe(nn.Module):
    """One linear classifier on the CLS tokens of the last blocks, optionally with mean patch tokens."""

    def __init__(self, width, blocks, avgpool, lr):
        super().__init__()
        self.blocks = blocks
        self.avgpool = avgpool
        self.lr = lr
        self.linear = nn.Linear(width * (blocks + avgpool), 1000)
        self.linear.weight.data.normal_(mean=0.0, std=0.01)
        self.linear.bias.data.zero_()

    @property
    def name(self):
        return f"blocks={self.blocks} avgpool={self.avgpool} lr={self.lr:g}"

    def forward(self, tokens, prefix):
        features = [value[:, 0] for value in tokens[-self.blocks:]]
        if self.avgpool:
            features.append(tokens[-1][:, prefix:].mean(dim=1))
        return self.linear(torch.cat(features, dim=-1))


class ClassificationHeads(nn.Module):
    """The protocol's grid of linear classifiers, trained together on shared features."""

    def __init__(self, probes):
        super().__init__()
        self.probes = nn.ModuleList(probes)

    @property
    def blocks(self):
        return max(probe.blocks for probe in self.probes)

    def forward(self, tokens, prefix):
        return {probe.name: probe(tokens, prefix) for probe in self.probes}


class SegmentationProbe(nn.Module):
    """Dropout, BatchNorm and a 1x1 convolution on the last block's normalised patch tokens.

    DINOv2's head has no dropout; DINOv3's applies Dropout2d(0.1) before the BatchNorm.
    """

    def __init__(self, width, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout2d(dropout)
        self.bn = nn.BatchNorm2d(width)
        self.conv = nn.Conv2d(width, CLASSES, 1)
        self.conv.weight.data.normal_(mean=0.0, std=0.01)
        self.conv.bias.data.zero_()

    def forward(self, features):
        return self.conv(self.bn(self.dropout(features)))


def classification_logits(model, heads, images, precision):
    tokens = last_blocks(model, images, getattr(heads, "module", heads).blocks, precision)
    return heads(tokens, model.num_prefix_tokens)


def segmentation_logits(model, probe, images, precision):
    """Predict at the input resolution, centre-padding to whole patches as DINOv2's CenterPadding does."""
    height, width = images.shape[-2:]
    patch_height, patch_width = model.patch_embed.patch_size
    pad_height, pad_width = -height % patch_height, -width % patch_width
    top, left = pad_height // 2, pad_width // 2
    padded = F.pad(images, (left, pad_width - left, top, pad_height - top))
    tokens = last_blocks(model, padded, 1, precision)[-1][:, model.num_prefix_tokens:]
    grid = tokens.transpose(1, 2).reshape(
        len(images), -1, padded.shape[-2] // patch_height, padded.shape[-1] // patch_width,
    )
    logits = F.interpolate(probe(grid), size=padded.shape[-2:], mode="bilinear", align_corners=False)
    return logits[..., top:top + height, left:left + width]


def slide_logits(model, probe, image, crop, precision):
    """mmseg's slide inference: average overlapping crop predictions over the whole image."""
    _, _, height, width = image.shape
    rows = max(height - crop + SEGMENT_STRIDE - 1, 0) // SEGMENT_STRIDE + 1
    columns = max(width - crop + SEGMENT_STRIDE - 1, 0) // SEGMENT_STRIDE + 1
    logits = image.new_zeros((1, CLASSES, height, width))
    count = image.new_zeros((1, 1, height, width))
    for row in range(rows):
        for column in range(columns):
            bottom = min(row * SEGMENT_STRIDE + crop, height)
            right = min(column * SEGMENT_STRIDE + crop, width)
            top, left = max(bottom - crop, 0), max(right - crop, 0)
            window = image[..., top:bottom, left:right]
            logits[..., top:bottom, left:right] += segmentation_logits(model, probe, window, precision)
            count[..., top:bottom, left:right] += 1
    return logits / count


def segmentation_schedule(name, iterations):
    """Learning-rate factors of DINOv2's warmup and poly decay, or DINOv3's WarmupOneCycleLR.

    Both ramp linearly from WARMUP_RATIO and scale the ramp by the linear decay (1 - step / iterations).
    After warmup, DINOv2 keeps decaying linearly; DINOv3 follows a cosine over all iterations,
    evaluated at step + 1.
    """

    def factor(step):
        if step < WARMUP_ITERATIONS:
            return (1 - (1 - step / WARMUP_ITERATIONS) * (1 - WARMUP_RATIO)) * (1 - step / iterations)
        if name == "poly":
            return 1 - step / iterations
        return 0.5 * (1 + math.cos(math.pi * (step + 1) / iterations))

    return factor


def train_probes(model, head, loader, *, task, protocol, iterations, batch_size, precision, device, rank=0):
    """Train the probes on a frozen backbone; batch_size is the global batch that scales the learning rates."""
    if task == "classify":
        # Each probe keeps its own learning rate, scaled linearly from a global batch of 256.
        probes = getattr(head, "module", head).probes
        optimizer = torch.optim.SGD(
            [{"params": probe.parameters(), "lr": probe.lr * batch_size / 256} for probe in probes],
            momentum=0.9, weight_decay=0,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations, eta_min=0)
    else:
        settings = PROTOCOLS[protocol]
        optimizer = torch.optim.AdamW(head.parameters(), lr=SEGMENT_LR, weight_decay=settings["weight_decay"])
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, segmentation_schedule(settings["schedule"], iterations),
        )
    head.train()
    batches = cycle(loader)
    for step in range(1, iterations + 1):
        batch = next(batches)
        images = batch[0].to(device, non_blocking=True)
        targets = batch[1].to(device, non_blocking=True)
        if task == "classify":
            logits = classification_logits(model, head, images, precision)
            loss = sum(F.cross_entropy(value, targets) for value in logits.values())
        else:
            logits = segmentation_logits(model, head, images, precision)
            # Both codebases average over every pixel, so ignored pixels dilute the loss.
            loss = F.cross_entropy(logits, targets, ignore_index=IGNORE, reduction="none").mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if rank == 0 and (step % 500 == 0 or step == iterations):
            print(f"probe step={step}/{iterations} loss={loss.item():.4f}", flush=True)
    head.eval()


@torch.no_grad()
def classification_metrics(predict, heads, loader, *, device, real=None):
    """Top-1 of each named head, summed over processes.

    predict maps images to a dict of logits by head name. real lists the accepted ReaL labels for
    each dataset index, so ReaL needs batches that carry indices third.
    """
    correct = dict.fromkeys(heads, 0)
    real_correct = dict.fromkeys(heads, 0)
    total = real_count = 0
    for batch in loader:
        images, targets = batch[0], batch[1]
        accepted = None
        if real is not None:
            if len(batch) < 3:
                raise ValueError("ReaL needs loaders whose batches carry dataset indices.")
            accepted = [real[int(index)] for index in batch[2]]
        for name, logits in predict(images.to(device)).items():
            predictions = logits.argmax(1).cpu()
            correct[name] += (predictions == targets).sum().item()
            if accepted is not None:
                real_correct[name] += sum(
                    prediction in labels for prediction, labels in zip(predictions.tolist(), accepted) if labels
                )
        total += len(targets)
        if accepted is not None:
            real_count += sum(bool(labels) for labels in accepted)
    counts = distributed.all_sum(torch.tensor(
        [total, real_count, *correct.values(), *real_correct.values()], dtype=torch.float64, device=device,
    )).tolist()
    total, real_count = int(counts[0]), int(counts[1])
    correct = dict(zip(heads, counts[2:2 + len(heads)]))
    real_correct = dict(zip(heads, counts[2 + len(heads):]))
    if real is not None and not real_count:
        raise ValueError("No validation images had accepted ReaL labels.")
    results = {}
    for name, count in correct.items():
        results[name] = {"top1": 100 * count / total, "images": total}
        if real is not None:
            results[name].update(real_top1=100 * real_correct[name] / real_count, real_images=real_count)
    return results


@torch.no_grad()
def segmentation_metrics(model, probe, loader, *, crop, precision, device):
    """mIoU with slide inference, from list batches as collate_lists produces, summed over processes."""
    confusion = torch.zeros((CLASSES, CLASSES), dtype=torch.int64)
    for batch in loader:
        for image, target in zip(batch[0], batch[1], strict=True):
            logits = slide_logits(model, probe, image[None].to(device), crop, precision)
            logits = F.interpolate(logits, size=target.shape, mode="bilinear", align_corners=False)
            target = target.to(device)
            valid = target >= 0
            pixels = (CLASSES * target[valid] + logits[0].argmax(0)[valid]).cpu()
            confusion += torch.bincount(pixels, minlength=CLASSES**2).view(CLASSES, CLASSES)
    confusion = distributed.all_sum(confusion.to(device)).cpu()
    intersection = confusion.diag()
    union = confusion.sum(0) + confusion.sum(1) - intersection
    present = union > 0
    if not present.any():
        raise ValueError("No valid ADE20k pixels were evaluated.")
    return {"miou": 100 * (intersection[present] / union[present]).mean().item()}


def backbone_macs(model, image_size):
    """Count patch projection, attention and MLP MACs for one image."""
    ph, pw = model.patch_embed.patch_size
    patches = (image_size // ph) * (image_size // pw)
    tokens = patches + model.num_prefix_tokens
    total = patches * model.patch_embed.proj.weight.numel()
    for block in model.blocks:
        weights = sum(
            layer.weight.numel() for layer in block.modules() if isinstance(layer, nn.Linear)
        )
        total += tokens * weights + 2 * tokens**2 * model.embed_dim
    return total


def build_probes(task, protocol, width):
    if task == "segment":
        return SegmentationProbe(width, PROTOCOLS[protocol]["dropout"])
    settings = PROTOCOLS[protocol]
    return ClassificationHeads([
        ClassificationProbe(width, blocks, avgpool, lr)
        for blocks in settings["blocks"] for avgpool in settings["avgpool"] for lr in LEARNING_RATES
    ])


def save_checkpoint(payload, path):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        name = temporary.name
    try:
        torch.save(payload, name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)

def load_probe(path, task, protocol, width):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if (saved["task"], saved["protocol"]) != (task, protocol):
        raise ValueError(f"The head was trained for {saved['task']} with the {saved['protocol']} protocol.")
    if task == "segment":
        probe = SegmentationProbe(width, PROTOCOLS[protocol]["dropout"])
        probe.load_state_dict(saved["state"])
        return probe
    probe = ClassificationProbe(width, saved["blocks"], saved["avgpool"], saved["lr"])
    probe.load_state_dict(saved["state"])
    return ClassificationHeads([probe])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=("classify", "segment"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--data", type=Path, required=True, help="glzn directory of IN1k or ADE20k SceneParsing.")
    parser.add_argument("--protocol", choices=tuple(PROTOCOLS), help="Inferred from the model name.")
    parser.add_argument("--native", action="store_true", help="Use the backbone's own ImageNet classifier.")
    parser.add_argument("--head", type=Path, help="Load a probe saved with --save-head instead of training.")
    parser.add_argument("--save-head", type=Path)
    parser.add_argument("--real-labels", type=Path, help="ReaL labels, one list per validation image.")
    parser.add_argument("--size", type=int, help="Classification crop or segmentation crop size.")
    parser.add_argument("--batch-size", type=int, help="Global probe batch; protocol default.")
    parser.add_argument("--iterations", type=int, help="Probe training iterations; protocol default.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16", help="Backbone autocast.")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    args.device, args.rank, args.world = distributed.setup(args.device)
    try:
        evaluate(parser, args)
    finally:
        distributed.cleanup()


def evaluate(parser, args):
    if args.native and (args.head or args.save_head or args.task == "segment"):
        parser.error("--native evaluates the backbone's ImageNet classifier without a probe.")
    for name, value in DEFAULTS[args.task].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.batch_size % args.world:
        parser.error("--batch-size is global and must be divisible by the number of processes.")
    config = json.loads(args.config.read_text())
    if not args.native and args.protocol is None:
        args.protocol = next((name for name in PROTOCOLS if name in config["model"]), None)
        if args.protocol is None:
            parser.error("Choose --protocol for this backbone, or --native for its classifier.")
    if config.get("weights"):
        config["weights"] = os.path.abspath(args.config.parent / config["weights"])
    seed = config.get("seed", 42)
    torch.manual_seed(seed)
    random.seed(seed)
    if args.student:
        checkpoint = torch.load(args.student, weights_only=True, map_location="cpu")
        if checkpoint["config"]["model"] != config["model"]:
            raise ValueError("The checkpoint and evaluation config specify different models.")
        model = load_model(config, depth=len(checkpoint["spans"]), load_weights=False)
        model.load_state_dict(checkpoint["model"])
        del checkpoint
    else:
        model = load_model(config)
    model.to(args.device).eval().requires_grad_(False)
    if args.native and model.num_classes != 1000:
        parser.error("This backbone has no ImageNet classifier.")
    if args.task == "classify" and any(args.size % patch for patch in model.patch_embed.patch_size):
        parser.error("--size must be divisible by the patch size.")

    local_batch = args.batch_size // args.world
    if args.task == "classify":
        evaluation = image_transform(model, args.size) if args.native else classification_transform(args.size, train=False)
        train_data = glzn_data.imagenet(args.data, "train", classification_transform(args.size, train=True))
        val = loader(
            glzn_data.imagenet(args.data, "val", evaluation), local_batch,
            train=False, rank=args.rank, world=args.world, workers=args.workers,
        )
    else:
        train_data = glzn_data.ade20k(args.data, "train", SegmentationTransform(args.protocol, args.size, train=True))
        val = loader(
            glzn_data.ade20k(args.data, "val", SegmentationTransform(args.protocol, args.size, train=False)), 1,
            train=False, rank=args.rank, world=args.world, workers=args.workers, collate_fn=collate_lists,
        )

    head = None
    if args.head:
        head = load_probe(args.head, args.task, args.protocol, model.embed_dim).to(args.device)
    elif not args.native:
        head = build_probes(args.task, args.protocol, model.embed_dim)
        if args.world > 1:
            # DINOv2's segmentation head normalises with SyncBN across all processes.
            head = nn.SyncBatchNorm.convert_sync_batchnorm(head)
        head.to(args.device)
        trainable = DistributedDataParallel(head, device_ids=[args.device.index]) if args.world > 1 else head
        train = loader(
            train_data, local_batch, train=True, rank=args.rank, world=args.world, seed=seed, workers=args.workers,
        )
        train_probes(
            model, trainable, train, task=args.task, protocol=args.protocol, iterations=args.iterations,
            batch_size=args.batch_size, precision=args.precision, device=args.device, rank=args.rank,
        )

    if args.task == "segment":
        probe = head
        result = segmentation_metrics(
            model, probe, val, crop=args.size, precision=args.precision, device=args.device,
        )
    else:
        real = json.loads(args.real_labels.read_text()) if args.real_labels else None
        if args.native:
            probe = None
            result = classification_metrics(
                lambda images: {"native": model(images)}, ["native"], val, device=args.device, real=real,
            )["native"]
        else:
            probes = head.probes
            grid = classification_metrics(
                lambda images: classification_logits(model, head, images, args.precision),
                [probe.name for probe in probes], val, device=args.device, real=real,
            )
            # As in the official code, the reported head is the one with the best top-1 on validation.
            probe = max(probes, key=lambda probe: grid[probe.name]["top1"])
            result = grid[probe.name]
            if len(probes) > 1:
                result = result | {"grid": {name: values["top1"] for name, values in grid.items()}}
    if args.rank:
        return

    if probe is not None:
        saved = {"task": args.task, "protocol": args.protocol, "state": probe.state_dict()}
        if args.task == "classify":
            saved.update(blocks=probe.blocks, avgpool=probe.avgpool, lr=probe.lr)
            result.update(head={"blocks": probe.blocks, "avgpool": probe.avgpool, "lr": probe.lr})
        if args.save_head:
            save_checkpoint(saved, args.save_head)
    # Patch-14 segmentation crops are centre-padded, so 512 runs at 518.
    patch = model.patch_embed.patch_size[0]
    compute_size = math.ceil(args.size / patch) * patch
    classifier = model.get_classifier()
    classifier_params = sum(parameter.numel() for parameter in classifier.parameters())
    result.update(
        model=config["model"], protocol=args.protocol, depth=len(model.blocks), input_size=compute_size,
        backbone_params=sum(parameter.numel() for parameter in model.parameters()) - classifier_params,
        backbone_gmacs=backbone_macs(model, compute_size) / 1e9,
    )
    report = json.dumps(result, indent=2) + "\n"
    if args.report:
        args.report.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
