from __future__ import annotations
import random
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence, Union
if TYPE_CHECKING:
    from vit.aux_features import AuxScaler
import numpy as np
import torch
from torch.utils.data import Dataset

def _rand_bbox(height: int, width: int, lam: float) -> tuple[int, int, int, int]:
    cut_rat = float(np.sqrt(max(0.0, 1.0 - lam)))
    cut_w = int(width * cut_rat)
    cut_h = int(height * cut_rat)
    if cut_w < 1 or cut_h < 1:
        return (0, 0, width, height)
    cx = np.random.randint(width)
    cy = np.random.randint(height)
    x1 = int(np.clip(cx - cut_w // 2, 0, width))
    y1 = int(np.clip(cy - cut_h // 2, 0, height))
    x2 = int(np.clip(cx + cut_w // 2, 0, width))
    y2 = int(np.clip(cy + cut_h // 2, 0, height))
    if x2 <= x1:
        x2 = min(x1 + 1, width)
    if y2 <= y1:
        y2 = min(y1 + 1, height)
    return (x1, y1, x2, y2)

def cutmix_scalograms(x_a: torch.Tensor, x_b: torch.Tensor, *, alpha: float=1.0) -> tuple[torch.Tensor, float, tuple[int, int, int, int]]:
    if x_a.shape != x_b.shape:
        raise ValueError(f'shape mismatch: {x_a.shape} vs {x_b.shape}')
    (_, height, width) = x_a.shape
    lam = float(np.random.beta(alpha, alpha))
    (x1, y1, x2, y2) = _rand_bbox(height, width, lam)
    mixed = x_a.clone()
    mixed[:, y1:y2, x1:x2] = x_b[:, y1:y2, x1:x2]
    box_area = (x2 - x1) * (y2 - y1)
    lam_adj = 1.0 - box_area / float(height * width)
    return (mixed, lam_adj, (x1, y1, x2, y2))

def soft_label_from_cutmix(label_a: int, label_b: int, lam: float, num_classes: int=2) -> torch.Tensor:
    soft = torch.zeros(num_classes, dtype=torch.float32)
    soft[label_a] += lam
    soft[label_b] += 1.0 - lam
    return soft
IMG_H = 64
IMG_W = 1024
PATCH_SIZE = 16
FREQ_PATCHES = IMG_H // PATCH_SIZE
TIME_PATCHES = IMG_W // PATCH_SIZE
NUM_SPATIAL_PATCHES = FREQ_PATCHES * TIME_PATCHES
SCALO_CLIP = 30.0

def resolve_project_root(start: Optional[Path]=None) -> Path:
    root = (start or Path.cwd()).resolve()
    if root.name == 'vit':
        return root.parent
    if (root / 'vit' / 'processed').exists():
        return root
    if (root.parent / 'vit' / 'processed').exists():
        return root.parent
    return root

def t_valid_from_valid_length(valid_length: int, stride: int=4) -> int:
    return int(valid_length) // int(stride)

def make_patch_mask(t_valid: int, img_w: int=IMG_W, patch_size: int=PATCH_SIZE) -> np.ndarray:
    n_time = img_w // patch_size
    first_masked = int(np.ceil(t_valid / patch_size))
    time_mask = np.arange(n_time) >= first_masked
    patch_mask = np.broadcast_to(time_mask, (FREQ_PATCHES, n_time)).reshape(-1)
    return patch_mask.astype(np.bool_)

@dataclass
class ScalogramDataItem:
    index: int
    x: torch.Tensor
    label: int
    t_valid: int
    patch_mask: torch.Tensor
    event_id: str
    valid_length: int
    label_soft: Optional[torch.Tensor] = None
    aux: Optional[torch.Tensor] = None

class ScalogramDataset(Dataset):

    def __init__(self, dataset_name: str, indices: Optional[Sequence[int]]=None, processed_root: Optional[Union[str, Path]]=None, normalize: bool=True, dtype: torch.dtype=torch.float32) -> None:
        self.dataset_name = dataset_name
        project_root = resolve_project_root()
        root = Path(processed_root or project_root / 'vit' / 'processed')
        data_dir = root / dataset_name
        x_path = data_dir / 'X.npy'
        meta_path = data_dir / 'meta.npz'
        if not x_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f'Expected {x_path} and {meta_path}. Run data_ingestion.ipynb first.')
        self.X = np.load(x_path, mmap_mode='r')
        meta = np.load(meta_path)
        self.labels = meta['labels'].astype(np.int64)
        self.event_ids = meta['event_ids']
        self.valid_lengths = meta['valid_lengths'].astype(np.int32)
        self.stride = int(meta['stride'])
        self.t_pad = int(meta.get('t_pad', IMG_W))
        self.aux_all: Optional[np.ndarray] = meta['aux'].astype(np.float32) if 'aux' in meta.files else None
        self.aux_cols: Optional[list[int]] = None
        self.aux_scaler: Optional[AuxScaler] = None
        n = len(self.labels)
        if self.X.shape != (n, 3, IMG_H, self.t_pad):
            raise ValueError(f'Unexpected X shape {self.X.shape}, N={n}')
        self.indices = np.arange(n, dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
        self.normalize = normalize
        self.dtype = dtype

    def __len__(self) -> int:
        return len(self.indices)

    def _transform(self, x: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.asarray(x, dtype=np.float32))
        if self.normalize:
            t = (t / SCALO_CLIP).clamp(-1.0, 1.0)
        return t.to(dtype=self.dtype)

    def get_item(self, index: int) -> ScalogramDataItem:
        i = int(self.indices[index])
        x_np = np.asarray(self.X[i], dtype=np.float32)
        vl = int(self.valid_lengths[i])
        tv = min(t_valid_from_valid_length(vl, self.stride), IMG_W)
        patch_mask = make_patch_mask(tv)
        event_id = str(self.event_ids[i])
        aux_tensor: Optional[torch.Tensor] = None
        if self.aux_all is not None and self.aux_cols is not None:
            raw = self.aux_all[i, self.aux_cols]
            if self.aux_scaler is not None:
                raw = self.aux_scaler.transform_row(raw)
            else:
                raw = raw.astype(np.float32)
            aux_tensor = torch.from_numpy(np.asarray(raw, dtype=np.float32))
        return ScalogramDataItem(index=i, x=self._transform(x_np), label=int(self.labels[i]), t_valid=tv, patch_mask=torch.from_numpy(patch_mask), event_id=event_id, valid_length=vl, aux=aux_tensor)

    def __getitem__(self, index: int) -> ScalogramDataItem:
        return self.get_item(index)

class SyntheticScalogramDataset(ScalogramDataset):
    name = 'scalogram_synthetic'

    def __init__(self, indices: Optional[Sequence[int]]=None, processed_root: Optional[Union[str, Path]]=None, normalize: bool=True, dtype: torch.dtype=torch.float32) -> None:
        super().__init__(self.name, indices=indices, processed_root=processed_root, normalize=normalize, dtype=dtype)

class SyntheticScalogramDatasetCutMix(SyntheticScalogramDataset):

    def __init__(self, indices: Optional[Sequence[int]]=None, processed_root: Optional[Union[str, Path]]=None, normalize: bool=True, dtype: torch.dtype=torch.float32, *, cutmix_prob: float=1.0, cutmix_alpha: float=1.0) -> None:
        super().__init__(indices=indices, processed_root=processed_root, normalize=normalize, dtype=dtype)
        self.cutmix_prob = float(cutmix_prob)
        self.cutmix_alpha = float(cutmix_alpha)

    def _random_partner_index(self, index: int) -> int:
        n = len(self)
        if n <= 1:
            return index
        partner = random.randint(0, n - 1)
        while partner == index:
            partner = random.randint(0, n - 1)
        return partner

    def __getitem__(self, index: int) -> ScalogramDataItem:
        item_a = self.get_item(index)
        if random.random() > self.cutmix_prob:
            return item_a
        item_b = self.get_item(self._random_partner_index(index))
        (x_mix, lam, _) = cutmix_scalograms(item_a.x, item_b.x, alpha=self.cutmix_alpha)
        label_soft = soft_label_from_cutmix(item_a.label, item_b.label, lam)
        patch_mask = torch.zeros(NUM_SPATIAL_PATCHES, dtype=torch.bool)
        return ScalogramDataItem(index=item_a.index, x=x_mix, label=item_a.label, t_valid=IMG_W, patch_mask=patch_mask, event_id=item_a.event_id, valid_length=item_a.valid_length, label_soft=label_soft)

class JunyiScalogramDataset(ScalogramDataset):
    name = 'scalogram_junyi'

    def __init__(self, indices: Optional[Sequence[int]]=None, processed_root: Optional[Union[str, Path]]=None, normalize: bool=True, dtype: torch.dtype=torch.float32) -> None:
        super().__init__(self.name, indices=indices, processed_root=processed_root, normalize=normalize, dtype=dtype)

def collate_scalogram_items(batch: list[ScalogramDataItem]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor | list[str]] = {'x': torch.stack([b.x for b in batch]), 'label': torch.tensor([b.label for b in batch], dtype=torch.long), 't_valid': torch.tensor([b.t_valid for b in batch], dtype=torch.long), 'patch_mask': torch.stack([b.patch_mask for b in batch]), 'index': torch.tensor([b.index for b in batch], dtype=torch.long), 'valid_length': torch.tensor([b.valid_length for b in batch], dtype=torch.long), 'event_id': [b.event_id for b in batch]}
    if any((b.label_soft is not None for b in batch)):
        soft = []
        for b in batch:
            if b.label_soft is not None:
                soft.append(b.label_soft)
            else:
                hard = torch.zeros(2, dtype=torch.float32)
                hard[b.label] = 1.0
                soft.append(hard)
        out['label_soft'] = torch.stack(soft)
    if any((b.aux is not None for b in batch)):
        if not all((b.aux is not None for b in batch)):
            raise ValueError('batch mixes samples with and without aux features')
        out['aux'] = torch.stack([b.aux for b in batch])
    return out

def stratified_event_split(event_ids: np.ndarray, labels: np.ndarray, *, frac_train: float=0.7, frac_val: float=0.15, seed: int=0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    (unique_events, first_idx) = np.unique(event_ids, return_index=True)
    event_labels = labels[first_idx]
    rng = np.random.default_rng(seed)
    (train_groups, val_groups, test_groups) = ([], [], [])
    for lbl in np.unique(event_labels):
        group = rng.permutation(unique_events[event_labels == lbl])
        n = len(group)
        n_tr = int(round(frac_train * n))
        n_va = int(round(frac_val * n))
        train_groups.append(group[:n_tr])
        val_groups.append(group[n_tr:n_tr + n_va])
        test_groups.append(group[n_tr + n_va:])
    train_evs = np.concatenate(train_groups)
    val_evs = np.concatenate(val_groups)
    test_evs = np.concatenate(test_groups)
    all_idx = np.arange(len(event_ids))
    return (all_idx[np.isin(event_ids, train_evs)], all_idx[np.isin(event_ids, val_evs)], all_idx[np.isin(event_ids, test_evs)])

def event_level_split(event_ids: np.ndarray, labels: np.ndarray, val_frac: float=0.15, test_frac: float=0.15, seed: int=0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    unique_events = np.unique(event_ids)
    event_to_label = {}
    for eid in unique_events:
        rows = np.where(event_ids == eid)[0]
        event_to_label[eid] = int(labels[rows[0]])
    events = np.array(list(unique_events))
    y = np.array([event_to_label[e] for e in events], dtype=np.int64)
    n = len(events)
    perm = rng.permutation(n)
    events = events[perm]
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f'Not enough events ({n}) for train/val/test split.')
    train_events = set(events[:n_train])
    val_events = set(events[n_train:n_train + n_val])
    test_events = set(events[n_train + n_val:])
    all_idx = np.arange(len(event_ids))
    return (all_idx[np.isin(event_ids, list(train_events))], all_idx[np.isin(event_ids, list(val_events))], all_idx[np.isin(event_ids, list(test_events))])

def build_dataset_splits(dataset_name: str, seed: int=42, val_frac: float=0.1, test_frac: float=0.1, processed_root: Optional[Union[str, Path]]=None) -> dict[str, ScalogramDataset]:
    root = Path(processed_root or resolve_project_root() / 'vit' / 'processed')
    meta = np.load(root / dataset_name / 'meta.npz')
    (train_idx, val_idx, test_idx) = event_level_split(meta['event_ids'], meta['labels'], val_frac=val_frac, test_frac=test_frac, seed=seed)
    return {'train': ScalogramDataset(dataset_name, indices=train_idx, processed_root=root), 'val': ScalogramDataset(dataset_name, indices=val_idx, processed_root=root), 'test': ScalogramDataset(dataset_name, indices=test_idx, processed_root=root)}

def build_synthetic_splits(seed: int=42, val_frac: float=0.1, test_frac: float=0.1, processed_root: Optional[Union[str, Path]]=None) -> dict[str, ScalogramDataset]:
    return build_dataset_splits(SyntheticScalogramDataset.name, seed=seed, val_frac=val_frac, test_frac=test_frac, processed_root=processed_root)

def build_junyi_splits(seed: int=0, val_frac: float=0.15, test_frac: float=0.15, processed_root: Optional[Union[str, Path]]=None) -> dict[str, ScalogramDataset]:
    root = Path(processed_root or resolve_project_root() / 'vit' / 'processed')
    meta = np.load(root / JunyiScalogramDataset.name / 'meta.npz')
    frac_train = 1.0 - val_frac - test_frac
    if frac_train <= 0:
        raise ValueError(f'val_frac + test_frac must be < 1 (got {val_frac + test_frac})')
    (train_idx, val_idx, test_idx) = stratified_event_split(meta['event_ids'], meta['labels'], frac_train=frac_train, frac_val=val_frac, seed=seed)
    return {'train': ScalogramDataset(JunyiScalogramDataset.name, indices=train_idx, processed_root=root), 'val': ScalogramDataset(JunyiScalogramDataset.name, indices=val_idx, processed_root=root), 'test': ScalogramDataset(JunyiScalogramDataset.name, indices=test_idx, processed_root=root)}
