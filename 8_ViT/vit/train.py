from __future__ import annotations
import json
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from vit.dataset import ScalogramDataset, SyntheticScalogramDatasetCutMix, build_junyi_splits, build_synthetic_splits, collate_scalogram_items, resolve_project_root
from vit.masked_vit import create_masked_vit

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device(prefer: str='auto') -> torch.device:
    if prefer == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(prefer)

def class_weights_from_labels(labels: np.ndarray, num_classes: int=2) -> torch.Tensor:
    counts = np.bincount(labels.astype(np.int64), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)

def soft_cross_entropy(logits: torch.Tensor, target_soft: torch.Tensor, weight: Optional[torch.Tensor]=None) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    loss = -(target_soft * log_probs).sum(dim=-1)
    if weight is not None:
        class_scale = target_soft * weight.unsqueeze(0)
        loss = loss * class_scale.sum(dim=-1)
    return loss.mean()

def class_weights_from_dataset(ds: Dataset, num_classes: int=2) -> torch.Tensor:
    if isinstance(ds, ScalogramDataset):
        labels = ds.labels[ds.indices]
    else:
        labels = np.array([ds[i].label for i in range(len(ds))])
    return class_weights_from_labels(labels, num_classes=num_classes)

def apply_mantle_weight_mult(weights: torch.Tensor, mult: float) -> torch.Tensor:
    if abs(mult - 1.0) < 1e-09:
        return weights
    out = weights.clone()
    out[1] = 1.0 + mult * (float(weights[1]) - 1.0)
    return out

def resolve_class_weights(ds: Dataset, *, mantle_weight_mult: float=1.0) -> torch.Tensor:
    weights = class_weights_from_dataset(ds)
    return apply_mantle_weight_mult(weights, mantle_weight_mult)

def make_classification_loss(*, class_weights: Optional[torch.Tensor]=None, device: torch.device) -> nn.Module:
    if class_weights is not None:
        return nn.CrossEntropyLoss(weight=class_weights.to(device))
    return nn.CrossEntropyLoss()

def _safe_binary_auc(y_true: np.ndarray, scores: np.ndarray) -> Optional[float]:
    y_bin = y_true.astype(np.int64)
    if len(np.unique(y_bin)) < 2:
        return None
    try:
        return float(roc_auc_score(y_bin, scores))
    except ValueError:
        return None

def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, prob_arr: np.ndarray, *, num_classes: int=2) -> dict[str, Optional[float]]:
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    f1_per_class = f1_score(y_true, y_pred, average=None, labels=list(range(num_classes)), zero_division=0)
    crustal_f1 = float(f1_per_class[0])
    mantle_f1 = float(f1_per_class[1])
    mantle_mask = y_true == 1
    crustal_mask = y_true == 0
    mantle_recall = float((y_pred[mantle_mask] == 1).mean()) if mantle_mask.any() else 0.0
    crustal_recall = float((y_pred[crustal_mask] == 0).mean()) if crustal_mask.any() else 0.0
    crustal_auc = _safe_binary_auc((y_true == 0).astype(np.int64), prob_arr[:, 0])
    mantle_auc = _safe_binary_auc((y_true == 1).astype(np.int64), prob_arr[:, 1])
    per_class_aucs: list[float] = []
    for c in range(num_classes):
        a = _safe_binary_auc((y_true == c).astype(np.int64), prob_arr[:, c])
        if a is not None:
            per_class_aucs.append(a)
    overall_auc: Optional[float] = None
    if len(per_class_aucs) == num_classes:
        overall_auc = float(np.mean(per_class_aucs))
    return {'accuracy': acc, 'balanced_accuracy': bacc, 'macro_f1': macro_f1, 'crustal_f1': crustal_f1, 'mantle_f1': mantle_f1, 'crustal_recall': crustal_recall, 'mantle_recall': mantle_recall, 'crustal_auc': crustal_auc, 'mantle_auc': mantle_auc, 'overall_auc': overall_auc, 'auc': overall_auc}

@dataclass
class EpochMetrics:
    loss: float
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    crustal_f1: float
    mantle_f1: float
    mantle_recall: float
    crustal_recall: float
    crustal_auc: Optional[float] = None
    mantle_auc: Optional[float] = None
    overall_auc: Optional[float] = None
    auc: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

def _metrics_from_arrays(y_true: np.ndarray, y_pred: np.ndarray, prob_arr: np.ndarray, *, loss: float, num_classes: int=2) -> EpochMetrics:
    cls = compute_classification_metrics(y_true, y_pred, prob_arr, num_classes=num_classes)
    return EpochMetrics(loss=loss, accuracy=cls['accuracy'], balanced_accuracy=cls['balanced_accuracy'], macro_f1=cls['macro_f1'], crustal_f1=cls['crustal_f1'], mantle_f1=cls['mantle_f1'], mantle_recall=cls['mantle_recall'], crustal_recall=cls['crustal_recall'], crustal_auc=cls['crustal_auc'], mantle_auc=cls['mantle_auc'], overall_auc=cls['overall_auc'], auc=cls['overall_auc'])

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, *, num_classes: int=2, use_patch_mask: bool=True) -> tuple[EpochMetrics, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_y: list[int] = []
    all_pred: list[int] = []
    all_prob: list[list[float]] = []
    for batch in loader:
        x = batch['x'].to(device)
        y = batch['label'].to(device)
        patch_mask = batch['patch_mask'].to(device) if use_patch_mask else None
        aux = batch.get('aux')
        if aux is not None:
            aux = aux.to(device)
        logits = model(x, patch_mask=patch_mask, aux=aux)
        loss = criterion(logits, y)
        total_loss += float(loss.item())
        n_batches += 1
        prob = torch.softmax(logits, dim=1).cpu().numpy()
        pred = prob.argmax(axis=1)
        all_y.extend(y.cpu().numpy().tolist())
        all_pred.extend(pred.tolist())
        all_prob.extend(prob.tolist())
    y_true = np.array(all_y, dtype=np.int64)
    y_pred = np.array(all_pred, dtype=np.int64)
    prob_arr = np.array(all_prob, dtype=np.float64)
    mean_loss = total_loss / max(n_batches, 1)
    metrics = _metrics_from_arrays(y_true, y_pred, prob_arr, loss=mean_loss, num_classes=num_classes)
    return (metrics, y_true, y_pred, prob_arr)

def save_eval_report(out_dir: Union[str, Path], split: str, metrics: EpochMetrics, y_true: np.ndarray, y_pred: np.ndarray, *, num_classes: int=2) -> None:
    del y_true, y_pred, num_classes
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {'split': split, 'metrics': metrics.to_dict(), 'macro_f1': metrics.macro_f1, 'crustal_f1': metrics.crustal_f1, 'mantle_f1': metrics.mantle_f1, 'crustal_auc': metrics.crustal_auc, 'mantle_auc': metrics.mantle_auc, 'overall_auc': metrics.overall_auc, 'auc': metrics.overall_auc}
    with (out_dir / f'{split}_metrics.json').open('w') as f:
        json.dump(payload, f, indent=2)

def print_eval_summary(split: str, metrics: EpochMetrics, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    del y_true, y_pred

    def _fmt(v: Optional[float]) -> str:
        return f'{v:.4f}' if v is not None else 'n/a'
    print(f'\n=== {split} ===')
    print(f'  accuracy:          {metrics.accuracy:.4f}')
    print(f'  balanced_accuracy: {metrics.balanced_accuracy:.4f}')
    print(f'  macro_f1:          {metrics.macro_f1:.4f}')
    print(f'  crustal_f1:        {metrics.crustal_f1:.4f}')
    print(f'  mantle_f1:         {metrics.mantle_f1:.4f}')
    print(f'  overall_auc:       {_fmt(metrics.overall_auc)}')
    print(f'  crustal_auc:       {_fmt(metrics.crustal_auc)}')
    print(f'  mantle_auc:        {_fmt(metrics.mantle_auc)}')
    print(f'  mantle_recall:     {metrics.mantle_recall:.4f}')
    print(f'  crustal_recall:    {metrics.crustal_recall:.4f}')

def save_checkpoint(path: Union[str, Path], *, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, metrics: Optional[EpochMetrics]=None, args: Optional[dict]=None, scheduler: Optional[Any]=None, extra: Optional[dict]=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'metrics': metrics.to_dict() if metrics is not None else {}, 'args': args or {}}
    if scheduler is not None and hasattr(scheduler, 'state_dict'):
        payload['scheduler'] = scheduler.state_dict()
    if extra:
        payload.update(extra)
    torch.save(payload, path)

def _make_loaders_from_splits(splits: dict[str, ScalogramDataset], batch_size: int, num_workers: int, seed: Optional[int]=None) -> dict[str, DataLoader]:
    loaders = {}
    for (name, ds) in splits.items():
        loader_kwargs: dict = {'batch_size': batch_size, 'shuffle': name == 'train', 'num_workers': num_workers, 'collate_fn': collate_scalogram_items, 'pin_memory': False}
        if name == 'train' and seed is not None:
            generator = torch.Generator()
            generator.manual_seed(seed)
            loader_kwargs['generator'] = generator
        loaders[name] = DataLoader(ds, **loader_kwargs)
    return loaders

def make_synthetic_loaders(batch_size: int=8, seed: int=42, split_seed: int=0, val_frac: float=0.1, test_frac: float=0.1, num_workers: int=0, *, use_cutmix: bool=False, cutmix_alpha: float=1.0, cutmix_prob: float=1.0) -> dict[str, DataLoader]:
    splits = build_synthetic_splits(seed=split_seed, val_frac=val_frac, test_frac=test_frac)
    if use_cutmix:
        processed_root = resolve_project_root() / 'vit' / 'processed'
        splits['train'] = SyntheticScalogramDatasetCutMix(indices=splits['train'].indices, processed_root=processed_root, cutmix_alpha=cutmix_alpha, cutmix_prob=cutmix_prob)
    return _make_loaders_from_splits(splits, batch_size, num_workers, seed=seed)

def make_junyi_loaders(batch_size: int=8, seed: int=42, split_seed: int=0, val_frac: float=0.15, test_frac: float=0.15, num_workers: int=0, *, use_aux: bool=False, aux_cols: Optional[Sequence[int]]=None, aux_scaler: Optional[Any]=None, processed_root: Optional[Union[str, Path]]=None) -> dict[str, DataLoader]:
    from vit.aux_features import DEFAULT_AUX_COLS, attach_aux_to_splits, default_aux_scaler_path, load_aux_scaler_json
    root = Path(processed_root) if processed_root is not None else resolve_project_root() / 'vit' / 'processed'
    splits = build_junyi_splits(seed=split_seed, val_frac=val_frac, test_frac=test_frac, processed_root=root)
    if use_aux:
        cols = list(aux_cols) if aux_cols is not None else list(DEFAULT_AUX_COLS)
        if aux_scaler is None:
            scaler_path = default_aux_scaler_path(root)
            if scaler_path.exists():
                aux_scaler, saved_cols = load_aux_scaler_json(scaler_path)
                if aux_cols is None:
                    cols = saved_cols
        attach_aux_to_splits(splits, aux_cols=cols, scaler=aux_scaler)
    return _make_loaders_from_splits(splits, batch_size, num_workers, seed=seed)

def append_jsonl(path: Union[str, Path], record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(record) + '\n')

def load_history_jsonl(path: Union[str, Path]) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

def filter_history_records(records: list[dict], eval_run_name: Optional[str]=None) -> list[dict]:
    if not records:
        return []
    if eval_run_name:
        tagged = [r for r in records if r.get('eval_run_name') == eval_run_name]
        if tagged:
            return tagged
    runs: list[list[dict]] = []
    current: list[dict] = []
    for record in records:
        epoch = int(record['epoch'])
        if current and epoch <= int(current[-1]['epoch']):
            runs.append(current)
            current = []
        current.append(record)
    if current:
        runs.append(current)
    if runs:
        return runs[-1]
    return records

def metric_value(metrics: EpochMetrics, name: str) -> float:
    if name == 'macro_f1':
        return metrics.macro_f1
    if name == 'balanced_accuracy':
        return metrics.balanced_accuracy
    if name == 'accuracy':
        return metrics.accuracy
    if name == 'mantle_f1':
        return metrics.mantle_f1
    if name == 'crustal_f1':
        return metrics.crustal_f1
    raise ValueError(f'unknown metric: {name}')

def print_best_checkpoint_summary(ckpt_path: Union[str, Path], *, best_metric_name: str='macro_f1') -> None:
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    epoch = ckpt.get('epoch', '?')
    metrics_dict = ckpt.get('metrics', {})
    value = metrics_dict.get(best_metric_name)
    print(f'\n=== best checkpoint ({ckpt_path.name}, epoch {epoch}) ===')
    if value is not None:
        print(f'  best val {best_metric_name}: {value:.4f}')
    for key in ('accuracy', 'balanced_accuracy', 'macro_f1', 'crustal_f1', 'mantle_f1', 'overall_auc', 'crustal_auc', 'mantle_auc', 'mantle_recall', 'crustal_recall', 'auc', 'loss'):
        if key in metrics_dict and metrics_dict[key] is not None:
            v = metrics_dict[key]
            if isinstance(v, float):
                print(f'  {key}: {v:.4f}')
            else:
                print(f'  {key}: {v}')

def plot_training_curves(history: list[dict], out_path: Union[str, Path], *, best_epoch: Optional[int]=None) -> None:
    import matplotlib.pyplot as plt
    if not history:
        return
    epochs = [r['epoch'] for r in history]
    train_loss = [r['train_loss'] for r in history]
    val_loss = [r.get('val_loss') for r in history]
    val_f1 = [r.get('val_macro_f1') for r in history]
    train_f1 = [r.get('train_macro_f1') for r in history]
    (fig, axes) = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_loss, 'o-', label='train', markersize=4)
    if any((v is not None for v in val_loss)):
        axes[0].plot(epochs, val_loss, 'o-', label='val', markersize=4)
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('loss')
    axes[0].set_title('train vs val loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    if any((v is not None for v in val_f1)):
        axes[1].plot(epochs, val_f1, 'o-', label='val macro F1', markersize=4)
    if any((v is not None for v in train_f1)):
        axes[1].plot(epochs, train_f1, 'o-', label='train macro F1', markersize=4)
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel('macro F1')
    axes[1].set_title('train vs val macro F1')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    if best_epoch is not None:
        for ax in axes:
            ax.axvline(best_epoch, color='green', linestyle='--', alpha=0.6, label='best')
        axes[1].legend()
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def generate_training_reports(*, history_path: Union[str, Path], reports_dir: Union[str, Path], best_epoch: Optional[int], eval_run_name: Optional[str]=None) -> None:
    reports_dir = Path(reports_dir)
    if eval_run_name is None:
        eval_run_name = reports_dir.name if reports_dir.name != 'eval_reports' else None
    all_records = load_history_jsonl(history_path)
    history = filter_history_records(all_records, eval_run_name=eval_run_name)
    if not history and history_path != reports_dir / 'history.jsonl':
        per_run_path = reports_dir / 'history.jsonl'
        all_records = load_history_jsonl(per_run_path)
        history = filter_history_records(all_records, eval_run_name=eval_run_name)
    plot_training_curves(history, reports_dir / 'train_val_curves.png', best_epoch=best_epoch)
    print(f'saved plots to {reports_dir}')

def resolve_run_dir(ckpt_dir: Path, eval_run_name: Optional[str]) -> Path:
    if eval_run_name:
        return ckpt_dir / 'eval_reports' / str(eval_run_name)
    return ckpt_dir

def _patch_mask_batch(batch: dict, use_mask: bool, device: torch.device) -> Optional[torch.Tensor]:
    if not use_mask:
        return None
    return batch['patch_mask'].to(device)

def _model_forward(model: nn.Module, batch: dict, device: torch.device, use_patch_mask: bool) -> torch.Tensor:
    x = batch['x'].to(device)
    patch_mask = _patch_mask_batch(batch, use_patch_mask, device)
    aux = batch.get('aux')
    if aux is not None:
        aux = aux.to(device)
    return model(x, patch_mask=patch_mask, aux=aux)

def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device, use_patch_mask: bool) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = _model_forward(model, batch, device, use_patch_mask)
        if 'label_soft' in batch:
            y_soft = batch['label_soft'].to(device)
            weight = getattr(criterion, 'weight', None)
            loss = soft_cross_entropy(logits, y_soft, weight=weight)
        else:
            y = batch['label'].to(device)
            loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        n_batches += 1
    return total_loss / max(n_batches, 1)

def _format_val_line(metrics: EpochMetrics) -> str:
    oauc = f'{metrics.overall_auc:.4f}' if metrics.overall_auc is not None else 'n/a'
    return f'val_loss={metrics.loss:.4f}  val_acc={metrics.accuracy:.4f}  val_bacc={metrics.balanced_accuracy:.4f}  macro_f1={metrics.macro_f1:.4f}  crust_f1={metrics.crustal_f1:.4f}  mantle_f1={metrics.mantle_f1:.4f}  overall_auc={oauc}  mantle_recall={metrics.mantle_recall:.4f}'

def _finalize_training(model: nn.Module, loaders: dict[str, DataLoader], criterion: nn.Module, device: torch.device, use_patch_mask: bool, ckpt_dir: Path, reports_dir: Path, history_path: Path, *, best_metric_name: str, plot_reports: bool, stop_reason: str, eval_run_name: Optional[str]=None) -> None:
    best_path = ckpt_dir / 'best.pt'
    if not best_path.exists():
        print('no best checkpoint found; skipping final eval')
        return
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    best_epoch = int(ckpt.get('epoch', 0))
    print(f'\n--- training finished ({stop_reason}) ---')
    print_best_checkpoint_summary(best_path, best_metric_name=best_metric_name)
    splits_to_eval = [('val', loaders['val'])]
    if len(loaders['test'].dataset) >= 2:
        splits_to_eval.append(('test', loaders['test']))
    else:
        print('\n(skip test eval: test split has <2 samples)')
    for (split_name, loader) in splits_to_eval:
        (metrics, y_true, y_pred, _) = evaluate(model, loader, criterion, device, use_patch_mask=use_patch_mask)
        print_eval_summary(split_name, metrics, y_true, y_pred)
        save_eval_report(reports_dir, split_name, metrics, y_true, y_pred)
    if plot_reports:
        generate_training_reports(history_path=history_path, reports_dir=reports_dir, best_epoch=best_epoch, eval_run_name=eval_run_name)
    print(f'\nrun dir (checkpoints + reports): {reports_dir}')

def aggregate_by_event(event_ids: Sequence[str], y_true: np.ndarray, y_pred: np.ndarray, prob_arr: np.ndarray, *, aggregation: str='mean_prob') -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, eid in enumerate(event_ids):
        groups[str(eid)].append(i)
    y_true_e, y_pred_e, prob_e, rows_per_event = [], [], [], []
    for eid in sorted(groups.keys()):
        idxs = groups[eid]
        labels = y_true[idxs]
        if not np.all(labels == labels[0]):
            raise ValueError(f'Event {eid!r} has inconsistent labels: {labels.tolist()}')
        y_true_e.append(int(labels[0]))
        rows_per_event.append(len(idxs))
        if aggregation == 'mean_prob':
            p = prob_arr[idxs].mean(axis=0)
            y_pred_e.append(int(np.argmax(p)))
            prob_e.append(p)
        else:
            raise ValueError(f'Unknown aggregation: {aggregation!r}')
    meta = {'aggregation': aggregation, 'n_events': len(y_true_e), 'n_rows': int(len(y_true)), 'rows_per_event_mean': float(np.mean(rows_per_event)), 'rows_per_event_min': int(np.min(rows_per_event)), 'rows_per_event_max': int(np.max(rows_per_event))}
    return (np.array(y_true_e, dtype=np.int64), np.array(y_pred_e, dtype=np.int64), np.stack(prob_e, axis=0), meta)

@torch.no_grad()
def evaluate_event_level(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, *, use_patch_mask: bool=True) -> tuple[EpochMetrics, np.ndarray, np.ndarray, dict[str, Any]]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_y: list[int] = []
    all_pred: list[int] = []
    all_prob: list[list[float]] = []
    all_event_ids: list[str] = []
    for batch in loader:
        x = batch['x'].to(device)
        y = batch['label'].to(device)
        patch_mask = batch['patch_mask'].to(device) if use_patch_mask else None
        aux = batch.get('aux')
        if aux is not None:
            aux = aux.to(device)
        logits = model(x, patch_mask=patch_mask, aux=aux)
        loss = criterion(logits, y)
        total_loss += float(loss.item())
        n_batches += 1
        prob = torch.softmax(logits, dim=1).cpu().numpy()
        pred = prob.argmax(axis=1)
        all_y.extend(y.cpu().numpy().tolist())
        all_pred.extend(pred.tolist())
        all_prob.extend(prob.tolist())
        all_event_ids.extend(batch['event_id'])
    y_true = np.array(all_y, dtype=np.int64)
    y_pred = np.array(all_pred, dtype=np.int64)
    prob_arr = np.array(all_prob, dtype=np.float64)
    mean_loss = total_loss / max(n_batches, 1)
    (y_true_e, y_pred_e, prob_e, meta) = aggregate_by_event(all_event_ids, y_true, y_pred, prob_arr)
    metrics = _metrics_from_arrays(y_true_e, y_pred_e, prob_e, loss=mean_loss)
    return (metrics, y_true_e, y_pred_e, meta)

def save_event_level_report(out_dir: Union[str, Path], split: str, metrics: EpochMetrics, y_true: np.ndarray, y_pred: np.ndarray, meta: dict[str, Any]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    payload = {'split': split, 'level': 'event', 'aggregation': meta.get('aggregation', 'mean_prob'), 'n_events': meta.get('n_events'), 'n_rows': meta.get('n_rows'), 'rows_per_event_mean': meta.get('rows_per_event_mean'), 'rows_per_event_min': meta.get('rows_per_event_min'), 'rows_per_event_max': meta.get('rows_per_event_max'), 'metrics': metrics.to_dict(), 'macro_f1': metrics.macro_f1, 'crustal_f1': metrics.crustal_f1, 'mantle_f1': metrics.mantle_f1, 'crustal_auc': metrics.crustal_auc, 'mantle_auc': metrics.mantle_auc, 'overall_auc': metrics.overall_auc, 'auc': metrics.overall_auc, 'confusion_matrix': cm.tolist(), 'class_names': ['crustal', 'mantle']}
    with (out_dir / f'{split}_metrics_event_level.json').open('w') as f:
        json.dump(payload, f, indent=2)

def run_event_level_eval(model: nn.Module, loaders: dict[str, DataLoader], criterion: nn.Module, device: torch.device, use_patch_mask: bool, run_dir: Union[str, Path]) -> None:
    run_dir = Path(run_dir)
    splits: list[tuple[str, DataLoader]] = [('val', loaders['val'])]
    if len(loaders['test'].dataset) >= 2:
        splits.append(('test', loaders['test']))
    for split_name, loader in splits:
        (metrics, y_true, y_pred, meta) = evaluate_event_level(model, loader, criterion, device, use_patch_mask=use_patch_mask)
        title = f"{split_name} event-level ({meta['aggregation']}; {meta['n_events']} events, {meta['n_rows']} rows)"
        print_eval_summary(title, metrics, y_true, y_pred)
        save_event_level_report(run_dir, split_name, metrics, y_true, y_pred, meta)

def _load_json_if_exists(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with path.open() as f:
        return json.load(f)

def train_one_junyi_seed(*, seed: int, run_name: str, ckpt_dir: Union[str, Path], init_checkpoint: str | None, use_patch_mask: bool, staged: bool=False, event_level_eval: bool=False, device: Optional[torch.device]=None) -> Union[tuple[dict, dict], tuple[dict, dict, Optional[dict], Optional[dict]]]:
    from vit.aux_features import DEFAULT_AUX_COLS
    EPOCHS = 40
    BATCH = 32
    LR = 2e-05
    WD = 0.2
    HEAD_DROP = 0.3
    DROP_PATH = 0.01
    MANTLE_MULT = 0.5
    PATIENCE = 8
    WARMUP_EPOCHS = 3
    FINETUNE_EPOCHS = 37
    WARMUP_LR = 0.0001
    AUX_COLS = list(DEFAULT_AUX_COLS)
    SPLIT_SEED = 0
    if device is None:
        device = get_device('auto')
    ckpt_dir = Path(ckpt_dir)
    set_seed(seed)
    run_dir = resolve_run_dir(ckpt_dir, run_name)
    print(f'\n{run_name}  seed={seed}')
    run_dir.mkdir(parents=True, exist_ok=True)
    history_path = run_dir / 'history.jsonl'
    if history_path.exists():
        history_path.unlink()
    loaders = make_junyi_loaders(batch_size=BATCH, seed=seed, split_seed=SPLIT_SEED, val_frac=0.15, test_frac=0.15, use_aux=True, aux_cols=AUX_COLS)
    model = create_masked_vit(num_classes=2, head_drop_rate=HEAD_DROP, drop_path_rate=DROP_PATH, use_aux=True, n_aux=len(AUX_COLS), aux_emb=32).to(device)
    if init_checkpoint:
        ckpt = torch.load(init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'], strict=False)
        print(f'loaded init from {init_checkpoint}')
    class_weights = resolve_class_weights(loaders['train'].dataset, mantle_weight_mult=MANTLE_MULT)
    criterion = make_classification_loss(class_weights=class_weights, device=device)
    best_metric_name = 'mantle_f1'
    best_metric_value = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    def run_epochs(epoch_start: int, epoch_end: int, optimizer: torch.optim.Optimizer, scheduler: CosineAnnealingLR, phase: str, early_stop: Optional[int]) -> None:
        nonlocal best_metric_value, best_epoch, epochs_without_improvement
        for epoch in range(epoch_start, epoch_end + 1):
            t0 = time.time()
            current_lr = optimizer.param_groups[0]['lr']
            train_loss = train_one_epoch(model, loaders['train'], criterion, optimizer, device, use_patch_mask)
            scheduler.step()
            (train_metrics, _, _, _) = evaluate(model, loaders['train'], criterion, device, use_patch_mask=use_patch_mask)
            (val_metrics, _, _, _) = evaluate(model, loaders['val'], criterion, device, use_patch_mask=use_patch_mask)
            elapsed = time.time() - t0
            record = {'epoch': epoch, 'phase': phase, 'train_loss': train_loss, 'lr': current_lr, **{f'val_{k}': v for k, v in val_metrics.to_dict().items()}, 'train_macro_f1': train_metrics.macro_f1, 'elapsed_s': elapsed}
            append_jsonl(history_path, record)
            print(f"{phase} ep {epoch:3d}  lr={current_lr:g}  tr_loss={train_loss:.4f}  {_format_val_line(val_metrics)}  ({elapsed:.1f}s)")
            current_metric = metric_value(val_metrics, best_metric_name)
            if current_metric > best_metric_value:
                best_metric_value = current_metric
                best_epoch = epoch
                epochs_without_improvement = 0
                save_checkpoint(run_dir / 'best.pt', model=model, optimizer=optimizer, epoch=epoch, metrics=val_metrics, args={'seed': seed, 'run_name': run_name, 'staged': staged}, scheduler=scheduler)
                print(f'  -> new best val {best_metric_name}={best_metric_value:.4f}')
            else:
                epochs_without_improvement += 1
            save_checkpoint(run_dir / 'last.pt', model=model, optimizer=optimizer, epoch=epoch, metrics=val_metrics, args={'seed': seed, 'run_name': run_name}, scheduler=scheduler)
            if early_stop is not None and epochs_without_improvement >= early_stop:
                print(f'early stop @ epoch {epoch}')
                break
    if staged:
        model.freeze_vit_backbone()
        print(f'warmup: {WARMUP_EPOCHS} epochs @ {WARMUP_LR:g}')
        head_params = list(model.iter_head_parameters())
        if not head_params:
            raise RuntimeError('no head parameters for warmup')
        opt = torch.optim.AdamW(head_params, lr=WARMUP_LR, weight_decay=WD)
        sched = CosineAnnealingLR(opt, T_max=max(WARMUP_EPOCHS, 1))
        run_epochs(1, WARMUP_EPOCHS, opt, sched, 'warmup', early_stop=None)
        save_checkpoint(run_dir / 'warmup_last.pt', model=model, optimizer=opt, epoch=WARMUP_EPOCHS, metrics=None, args={'phase': 'warmup', 'seed': seed}, scheduler=sched)
        model.unfreeze_vit_backbone()
        print(f'finetune: {FINETUNE_EPOCHS} epochs @ {LR:g}')
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        sched = CosineAnnealingLR(opt, T_max=max(FINETUNE_EPOCHS, 1))
        epochs_without_improvement = 0
        run_epochs(WARMUP_EPOCHS + 1, WARMUP_EPOCHS + FINETUNE_EPOCHS, opt, sched, 'finetune', early_stop=PATIENCE)
        stop_reason = f'staged warmup={WARMUP_EPOCHS} finetune={FINETUNE_EPOCHS}'
    else:
        print(f'training: {EPOCHS} epochs @ {LR:g}')
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        sched = CosineAnnealingLR(opt, T_max=max(EPOCHS, 1))
        run_epochs(1, EPOCHS, opt, sched, 'train', early_stop=PATIENCE)
        stop_reason = f'one-phase {EPOCHS} epochs'
    _finalize_training(model, loaders, criterion, device, use_patch_mask, run_dir, run_dir, history_path, best_metric_name=best_metric_name, plot_reports=True, stop_reason=stop_reason, eval_run_name=run_name)
    val = _load_json_if_exists(run_dir / 'val_metrics.json')
    test = _load_json_if_exists(run_dir / 'test_metrics.json')
    if event_level_eval:
        run_event_level_eval(model, loaders, criterion, device, use_patch_mask, run_dir)
        val_ev = _load_json_if_exists(run_dir / 'val_metrics_event_level.json')
        test_ev = _load_json_if_exists(run_dir / 'test_metrics_event_level.json')
        return val, test, val_ev, test_ev
    return val, test
