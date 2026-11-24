"""Image transforms and loaders for caller-provided datasets."""

from timm.data import create_transform, resolve_model_data_config
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torchvision import transforms


def image_transform(model, size):
    """The teacher's timm evaluation transform at a square input size."""
    data_config = resolve_model_data_config(model)
    data_config["input_size"] = (3, size, size)
    return create_transform(**data_config, is_training=False)


def training_transform(model, size, *, color_jitter=0.3, blur_prob=0.5):
    """The histopathology distillation augmentation, with the teacher's normalisation."""
    data_config = resolve_model_data_config(model)
    return transforms.Compose([
        transforms.Resize(size),
        transforms.RandomCrop(size),
        transforms.ColorJitter(
            brightness=color_jitter, contrast=color_jitter, saturation=color_jitter, hue=color_jitter,
        ),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=blur_prob),
        transforms.ToTensor(),
        transforms.Normalize(data_config["mean"], data_config["std"]),
    ])


def loader(dataset, batch_size, *, train, rank=0, world=1, seed=42, workers=8, collate_fn=None):
    """Shard a dataset over processes.

    Training shuffles with a DistributedSampler, so calling set_epoch(epoch) gives every process
    a disjoint part of the same permutation. Evaluation gives each process every world-th sample,
    without the padding DistributedSampler would add.
    """
    sampler = None
    if train:
        sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=seed, drop_last=True)
    else:
        dataset = Subset(dataset, range(rank, len(dataset), world))
    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, drop_last=train, num_workers=workers,
        collate_fn=collate_fn, pin_memory=True, persistent_workers=workers > 0,
    )
