"""GDP500 RNFLT-map dataset loading and preprocessing."""
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

RACE_MAP = {"Asian": "Asian", "Black or African American": "Black", "Black": "Black", "White": "White"}
INVALID_THRESHOLD = 0.0  # -1 / -2 mark the optic disc rim / cup (no RNFLT measured)
MAX_THICKNESS = 350.0    # micrometres; GDP500 maps span [-2, 350], median ~59, 99.9th pct ~255


def load_gdp500(data_dir, label="progression_md"):
    """Load every .npz in data_dir into memory.

    Returns maps (N,H,W) float32, labels (N,) int64, races (N,) str, ids (N,) str.
    """
    paths = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
    if not paths:
        raise FileNotFoundError(f"no .npz files found in {data_dir}")
    maps, labels, races, ids = [], [], [], []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            maps.append(z["rnflt"].astype(np.float32))
            labels.append(int(z[label]))
            races.append(RACE_MAP.get(str(z["race"]), str(z["race"])))
        ids.append(os.path.basename(p))
    return np.stack(maps), np.array(labels, dtype=np.int64), np.array(races), np.array(ids)


def preprocess(rnflt):
    """Map raw thickness to [0, 1]; invalid (negative) pixels become 0."""
    x = np.where(rnflt < INVALID_THRESHOLD, 0.0, rnflt)
    return np.clip(x / MAX_THICKNESS, 0.0, 1.0).astype(np.float32)


class RNFLTDataset(Dataset):
    """Single-channel RNFLT maps, replicated to 3 channels for ImageNet-pretrained backbones."""

    def __init__(self, maps, labels, img_size=224, train=False):
        self.x = torch.from_numpy(np.stack([preprocess(m) for m in maps])).unsqueeze(1)
        self.y = torch.from_numpy(labels).float()
        self.img_size = img_size
        self.train = train
        # ImageNet stats, applied after channel replication
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.y)

    def _augment(self, x):
        # x: (1,H,W). Light geometric augmentation only; intensities carry the clinical signal.
        if torch.rand(1) < 0.5:
            x = torch.flip(x, dims=[2])  # left/right eye mirror symmetry
        angle = (torch.rand(1).item() - 0.5) * 2 * 10 * np.pi / 180  # +/-10 degrees
        tx, ty = ((torch.rand(2) - 0.5) * 2 * 0.05).tolist()          # +/-5% shift
        scale = 1.0 + (torch.rand(1).item() - 0.5) * 0.1               # +/-5% zoom
        cos, sin = np.cos(angle) / scale, np.sin(angle) / scale
        theta = torch.tensor([[cos, -sin, tx], [sin, cos, ty]], dtype=torch.float32).unsqueeze(0)
        grid = F.affine_grid(theta, (1, *x.shape), align_corners=False)
        return F.grid_sample(x.unsqueeze(0), grid, align_corners=False, padding_mode="zeros").squeeze(0)

    def __getitem__(self, i):
        x = self.x[i]
        if self.train:
            x = self._augment(x)
        if x.shape[-1] != self.img_size:
            x = F.interpolate(x.unsqueeze(0), size=(self.img_size, self.img_size),
                              mode="bilinear", align_corners=False).squeeze(0)
        x = (x.expand(3, -1, -1) - self.mean) / self.std
        return x, self.y[i]
