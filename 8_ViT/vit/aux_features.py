from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union
import numpy as np
from vit.dataset import ScalogramDataset, build_junyi_splits
JUNYI_AUX_COLUMN_NAMES: tuple[str, ...] = ('dist_km', 'baz_deg', 'magnitude', 'depth_km', 'depth_rel_moho', 'ref_sn_start_s', 'ref_sn_end_s', 'ref_lg_start_s', 'ref_lg_end_s', 'mean_snlg', 'std_snlg')
DEFAULT_AUX_COLS: tuple[int, ...] = (0, 2, 3, 4, 5, 6, 7, 8)

def parse_aux_cols(spec: Optional[str]) -> list[int]:
    if spec is None or str(spec).strip() == '':
        return list(DEFAULT_AUX_COLS)
    return [int(x.strip()) for x in str(spec).split(',') if x.strip() != '']

def aux_column_names(cols: Sequence[int]) -> list[str]:
    names = list(JUNYI_AUX_COLUMN_NAMES)
    out: list[str] = []
    for i in cols:
        out.append(names[i] if 0 <= i < len(names) else f'col_{i}')
    return out

@dataclass
class AuxScaler:
    mean_: Optional[np.ndarray] = None
    scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> AuxScaler:
        x = np.asarray(X, dtype=np.float64)
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_ = np.where(self.scale_ < 1e-08, 1.0, self.scale_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError('AuxScaler.fit must be called before transform')
        x = np.asarray(X, dtype=np.float64)
        return (x - self.mean_) / self.scale_

    def transform_row(self, row: np.ndarray) -> np.ndarray:
        return self.transform(row.reshape(1, -1))[0].astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError('AuxScaler is not fitted')
        return {'mean': self.mean_.astype(np.float32).tolist(), 'scale': self.scale_.astype(np.float32).tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> AuxScaler:
        return cls(mean_=np.asarray(d['mean'], dtype=np.float32), scale_=np.asarray(d['scale'], dtype=np.float32))

def fit_aux_scaler_on_dataset(dataset: ScalogramDataset, aux_cols: Sequence[int]) -> AuxScaler:
    if dataset.aux_all is None:
        raise ValueError('dataset has no aux array in meta.npz')
    cols = list(aux_cols)
    x = dataset.aux_all[dataset.indices][:, cols]
    return AuxScaler().fit(x)

def attach_aux_to_splits(splits: dict[str, ScalogramDataset], *, aux_cols: Sequence[int], scaler: Optional[AuxScaler]=None) -> AuxScaler:
    cols = list(aux_cols)
    train_ds = splits['train']
    if train_ds.aux_all is None:
        raise ValueError("meta.npz has no 'aux' array; cannot use aux for this dataset")
    if scaler is None:
        scaler = fit_aux_scaler_on_dataset(train_ds, cols)
    for ds in splits.values():
        ds.aux_cols = cols
        ds.aux_scaler = scaler
    return scaler

def fit_junyi_aux_scaler(*, processed_root: Path, seed: int=0, val_frac: float=0.15, test_frac: float=0.15, aux_cols: Optional[Sequence[int]]=None) -> AuxScaler:
    cols = list(aux_cols) if aux_cols is not None else list(DEFAULT_AUX_COLS)
    splits = build_junyi_splits(seed=seed, val_frac=val_frac, test_frac=test_frac, processed_root=processed_root)
    return attach_aux_to_splits(splits, aux_cols=cols)

def save_aux_scaler_json(scaler: AuxScaler, path: Union[str, Path], *, aux_cols: Sequence[int]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'aux_cols': list(aux_cols), 'aux_column_names': aux_column_names(aux_cols), **scaler.to_dict()}
    with path.open('w') as f:
        json.dump(payload, f, indent=2)

def default_aux_scaler_path(processed_root: Optional[Union[str, Path]]=None) -> Path:
    root = Path(processed_root) if processed_root is not None else Path(__file__).resolve().parent / 'processed'
    return root / 'scalogram_junyi' / 'aux_scaler.json'

def load_aux_scaler_json(path: Union[str, Path]) -> tuple[AuxScaler, list[int]]:
    with Path(path).open() as f:
        payload = json.load(f)
    cols = [int(c) for c in payload.get('aux_cols', DEFAULT_AUX_COLS)]
    return AuxScaler.from_dict(payload), cols
