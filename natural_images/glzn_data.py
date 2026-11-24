"""Optional glzn readers for indexed IN1k and ADE20k shards."""

from pathlib import Path

from torch.utils.data import Dataset


class GlznDataset(Dataset):
    """Read existing glzn indexes and return the transformed fields followed by the sample index."""

    def __init__(self, root, fold, extensions, transform):
        self.root = Path(root)
        self.fold = fold
        self.extensions = extensions
        self.transform = transform
        self._data = self._open()
        self._size = len(self._data)

    def _open(self):
        try:
            from glzn.data.dataset import iTarDataset
        except ModuleNotFoundError as exc:
            if exc.name != "glzn":
                raise
            raise RuntimeError("Install glzn with natural_images/requirements-glzn.txt.") from exc
        return iTarDataset(
            self.root.name, self.root.parent, fold=self.fold, extensions=self.extensions,
            parse_if_missing=False, serialize=False, verbose=False,
        )

    def __getstate__(self):
        # Workers reopen the index instead of serialising glzn's reader.
        return vars(self) | {"_data": None}

    def __len__(self):
        return self._size

    def __getitem__(self, index):
        if self._data is None:
            self._data = self._open()
        return (*self.transform(*self._data[index]), index)


class _Classification:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image, label):
        return self.transform(image.convert("RGB")), int(label)


class _Segmentation:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image, mask):
        return self.transform(image.convert("RGB"), mask)


def imagenet(root, fold, transform):
    """IN1k items as (image, label, index), with transform applied to the RGB image."""
    return GlznDataset(root, fold, ["jpg", "cls"], _Classification(transform))


def ade20k(root, fold, transform):
    """ADE20k SceneParsing items as (*transform(image, mask), index); mask 0 is unlabelled."""
    return GlznDataset(root, fold, ["jpg", "semantic.seg8"], _Segmentation(transform))
