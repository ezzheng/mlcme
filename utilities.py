"""Shared utilities for the MohoNet notebooks.

Path constants, plot style, model definitions, training/evaluation
helpers, and standardized plotting (loss curves, ROC, confusion matrix).
Yay organization! 
"""

import os
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

UTILS_FILE   = Path(__file__).resolve()
MOHONET_ROOT = UTILS_FILE.parent
REPO_ROOT    = MOHONET_ROOT  
STORAGE_ROOT = MOHONET_ROOT / "0_storage"
ARTEFACT_ROOT = MOHONET_ROOT / "artefacts"

# Per-dataset subfolders inside 0_storage.
_RAW_SUBDIR = {
    "junyi": "0a_junyi_raw",
    "axel":  "0b_axel_raw",
}
_DATA_SUBDIR = {
    "junyi":     "0c_1d_junyi",
    "axel":      "0d_1d_axel",
    "synthetic": "0e_1d_synthetic",
}
_SCAL_SUBDIR = {
    "junyi":     "0f_2d_junyi",
    "axel":      "0g_2d_axel",
    "synthetic": "0h_2d_synthetic",
}


def raw_dir(dataset: str) -> Path:
    """Directory holding the raw recordings for a dataset."""
    return STORAGE_ROOT / _RAW_SUBDIR[dataset]


def data_dir(dataset: str) -> Path:
    """Directory holding ``training_data.npz`` for a dataset (1D)."""
    return STORAGE_ROOT / _DATA_SUBDIR[dataset]


def npz_path(dataset: str) -> Path:
    """Path to ``training_data.npz`` for one of: junyi, axel, synthetic."""
    return data_dir(dataset) / "training_data.npz"


def scalogram_dir(dataset: str) -> Path:
    """Directory holding ``X.npy`` + ``meta.npz`` for the 2D scalogram bundle."""
    return STORAGE_ROOT / _SCAL_SUBDIR[dataset]


def artefact_dir(part: str, dataset: str | None = None) -> Path:
    """Standard artefact directory, constructed from the part name and optional dataset name.
    """
    d = ARTEFACT_ROOT / part
    if dataset is not None:
        d = d / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


# Back-compat aliases (older notebooks may still import these).
DATA_ROOT      = STORAGE_ROOT
SCALOGRAM_ROOT = STORAGE_ROOT

# Constants
FS = 10.0
DT = 1.0 / FS
SN_FILT = (1.0, 4.0)
AUX_COLS = [0, 2, 3, 4, 5, 6, 7, 8]       # distance, magnitude, depth, depth_rel_moho, Sn/Lg window times
DEPTH_REL_MOHO_COL = 4                     # column index inside the full aux array
CLASS_NAMES = ("crustal", "mantle")

# Consistent colours used across all 1D and 2D experiment plots.
MODEL_COLORS = {
    "aux_only":                "#4c72b0",
    "baseline_depth_rel_moho": "#888888",
    "cnn_wave_only":           "#dd8452",
    "cnn":                     "#55a868",
    "cnn_scalogram_only":      "#dd8452",
    "cnn_scalogram+aux":       "#55a868",
    "pt_scalogram+aux":        "#c44e52",
    "ssl_scalogram+aux":       "#8172b3",
    "ptm_scalogram+aux":       "#937860",
    "sslm_scalogram+aux":      "#da8bc3",
}


# For reproducibility
def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Plot styles
def apply_plot_style() -> None:
    """Apply a clean matplotlib style. Falls back to DejaVu if the
    preferred Source Sans family is not installed."""
    preferred = ["Source Sans 3", "Source Sans Pro", "DejaVu Sans"]
    available = {f.name for f in mpl.font_manager.fontManager.ttflist}
    family = next((f for f in preferred if f in available), "DejaVu Sans")

    mpl.rcParams.update({
        "font.family":          family,
        "font.size":            11,
        "axes.titlesize":       11,
        "axes.labelsize":       10,
        "axes.spines.top":      False,
        "axes.spines.right":    False,
        "axes.grid":            True,
        "grid.alpha":           0.25,
        "grid.linestyle":       "-",
        "grid.linewidth":       0.6,
        "xtick.labelsize":      9,
        "ytick.labelsize":      9,
        "legend.fontsize":      9,
        "legend.frameon":       False,
        "figure.dpi":           110,
        "savefig.dpi":          200,
        "savefig.bbox":         "tight",
        "lines.linewidth":      1.6,
    })


# Event-level split

def split_events(event_ids, labels, frac_train=0.70, frac_val=0.15, seed=0):
    """Stratified 70/15/15 split on unique event ids.

    Returns
    -------
    train_evs, val_evs, test_evs : np.ndarray
        Disjoint arrays of event ids. Every row with `event_ids[i] in train_evs`
        is in the training set, etc.
    """
    unique_events, first_idx = np.unique(event_ids, return_index=True)
    event_labels = labels[first_idx]
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for lbl in np.unique(event_labels):
        group = rng.permutation(unique_events[event_labels == lbl])
        n = len(group)
        n_tr = int(round(frac_train * n))
        n_va = int(round(frac_val * n))
        tr.append(group[:n_tr])
        va.append(group[n_tr:n_tr + n_va])
        te.append(group[n_tr + n_va:])
    return np.concatenate(tr), np.concatenate(va), np.concatenate(te)


def split_samples_stratified(labels, frac_train=0.70, frac_val=0.15, seed=0):
    """Sample-level stratified 70/15/15 split (used for the synthetic dataset,
    which has no shared events between rows)."""
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for lbl in np.unique(labels):
        idx = np.flatnonzero(labels == lbl)
        idx = rng.permutation(idx)
        n = len(idx)
        n_tr = int(round(frac_train * n))
        n_va = int(round(frac_val * n))
        tr.append(idx[:n_tr])
        va.append(idx[n_tr:n_tr + n_va])
        te.append(idx[n_tr + n_va:])
    return np.concatenate(tr), np.concatenate(va), np.concatenate(te)


def print_split_summary(labels, masks, event_ids=None):
    """Print sizes and mantle fractions per split. ``masks`` is a dict of name -> bool mask."""
    for name, m in masks.items():
        n = int(m.sum())
        if n == 0:
            print(f"  {name:5s}: 0 rows")
            continue
        npos = int((labels[m] == 1).sum())
        s = f"  {name:5s}: {n:5d} rows   mantle={npos} ({npos/n:.1%})"
        if event_ids is not None:
            s += f"   events={len(np.unique(event_ids[m]))}"
        print(s)


# 1D model (waveform CNN)

class ResBlock1D(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_c, out_c, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1   = nn.BatchNorm1d(out_c)
        self.conv2 = nn.Conv1d(out_c, out_c, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn2   = nn.BatchNorm1d(out_c)
        if in_c == out_c and stride == 1:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv1d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_c),
            )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        idn = self.skip(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + idn)


class WaveformCNN(nn.Module):
    """ResNet-style 1D CNN over a 3-component waveform with an optional aux MLP head."""

    def __init__(self, n_aux=8, aux_emb=32, dropout=0.3, use_aux=True):
        super().__init__()
        self.use_aux = use_aux
        self.stem = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = ResBlock1D(32,  64,  stride=2)
        self.layer2 = ResBlock1D(64,  128, stride=2)
        self.layer3 = ResBlock1D(128, 256, stride=2)
        self.layer4 = ResBlock1D(256, 256, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)

        if use_aux:
            aux_out = nn.Linear(aux_emb, aux_emb)
            nn.init.normal_(aux_out.weight, std=0.01)
            nn.init.zeros_(aux_out.bias)
            self.aux_head = nn.Sequential(
                nn.Linear(n_aux, aux_emb),
                nn.ReLU(inplace=True),
                aux_out,
                nn.ReLU(inplace=True),
            )
            clf_in = 256 + aux_emb
        else:
            self.aux_head = None
            clf_in = 256

        clf_out = nn.Linear(128, 1)
        nn.init.normal_(clf_out.weight, std=0.01)
        nn.init.zeros_(clf_out.bias)
        self.classifier = nn.Sequential(
            nn.Linear(clf_in, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            clf_out,
        )

    def forward(self, x, aux):
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = self.gap(h).squeeze(-1)
        if self.use_aux:
            h = torch.cat([h, self.aux_head(aux)], dim=1)
        return self.classifier(h).squeeze(-1)


class WaveDataset(Dataset):
    """In-memory 1D waveform dataset."""

    def __init__(self, X, aux, y):
        self.X   = torch.from_numpy(np.ascontiguousarray(X)).float()
        self.aux = torch.from_numpy(np.ascontiguousarray(aux)).float()
        self.y   = torch.from_numpy(np.ascontiguousarray(y)).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.aux[i], self.y[i]


# 2D model (scalogram CNN)

class ResBlock2D(nn.Module):
    def __init__(self, in_c, out_c, stride=(2, 2)):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_c)
        if in_c == out_c and stride == (1, 1):
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        idn = self.skip(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + idn)


class ScalogramCNN(nn.Module):
    """ResNet-style 2D CNN over a (3, F, T) scalogram tensor with an optional aux MLP head."""

    def __init__(self, n_aux=8, aux_emb=32, dropout=0.3, use_aux=True):
        super().__init__()
        self.use_aux = use_aux
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=(3, 7), stride=(1, 2), padding=(1, 3), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 2), padding=(0, 1)),
        )
        self.layer1 = ResBlock2D(32,  64,  stride=(2, 2))
        self.layer2 = ResBlock2D(64,  128, stride=(2, 2))
        self.layer3 = ResBlock2D(128, 256, stride=(2, 2))
        self.layer4 = ResBlock2D(256, 256, stride=(2, 2))
        self.gap = nn.AdaptiveAvgPool2d(1)

        if use_aux:
            aux_out = nn.Linear(aux_emb, aux_emb)
            nn.init.normal_(aux_out.weight, std=0.01)
            nn.init.zeros_(aux_out.bias)
            self.aux_head = nn.Sequential(
                nn.Linear(n_aux, aux_emb),
                nn.ReLU(inplace=True),
                aux_out,
                nn.ReLU(inplace=True),
            )
            clf_in = 256 + aux_emb
        else:
            self.aux_head = None
            clf_in = 256

        clf_out = nn.Linear(256, 1)
        nn.init.normal_(clf_out.weight, std=0.01)
        nn.init.zeros_(clf_out.bias)
        self.classifier = nn.Sequential(
            nn.Linear(clf_in, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            clf_out,
        )

    def encode(self, x):
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        return self.gap(h).flatten(1)

    def forward(self, x, aux):
        h = self.encode(x)
        if self.use_aux:
            h = torch.cat([h, self.aux_head(aux)], dim=1)
        return self.classifier(h).squeeze(-1)


class ScalDataset(Dataset):
    """Lazy scalogram dataset that reads one sample at a time from a (possibly mmap-backed) array.

    Avoids loading the full ``(N, 3, F, T)`` tensor into memory.
    """

    def __init__(self, X_full, aux_subset, y_subset, idx_subset):
        self.X_full = X_full
        self.aux    = torch.from_numpy(np.ascontiguousarray(aux_subset)).float()
        self.y      = torch.from_numpy(np.ascontiguousarray(y_subset)).long()
        self.idx    = np.asarray(idx_subset, dtype=np.int64)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x_np = np.asarray(self.X_full[self.idx[i]], dtype=np.float32)
        return torch.from_numpy(x_np), self.aux[i], self.y[i]


# Training loop (generic across 1D/2D)

def train_model(
    model,
    train_loader,
    val_loader,
    device,
    pos_weight,
    epochs=40,
    lr=3e-4,
    weight_decay=1e-4,
    patience=8,
    warmup_steps=100,
    grad_clip=1.0,
    extra_params=None,
    verbose=True,
):
    """Train a binary-classification model that takes (x, aux) and returns logits.

    Returns
    -------
    history : list of dict
        Per-epoch records with keys ``epoch, tr_loss, va_loss, val_f1, val_auc``.
    best_state : dict
        State dict at the epoch with the highest validation mantle F1.
    best_epoch : int
    """
    model = model.to(device)
    params = list(model.parameters())
    if extra_params is not None:
        params = params + list(extra_params)
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, len(train_loader))
    warmup = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * steps_per_epoch - warmup_steps)
    )
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, schedulers=[warmup, cosine], milestones=[warmup_steps],
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_f1, best_state, bad = -1.0, None, 0
    best_epoch = 0
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, tot_n = 0.0, 0
        for xb, ab, yb in train_loader:
            xb = xb.to(device); ab = ab.to(device); yb = yb.to(device).float()
            opt.zero_grad()
            logits = model(xb, ab)
            loss = loss_fn(logits, yb)
            if not torch.isfinite(loss):
                sched.step(); continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
            opt.step(); sched.step()
            tot_loss += loss.item() * xb.size(0); tot_n += xb.size(0)
        tr_loss = tot_loss / max(tot_n, 1)

        y_v, s_v, va_loss = _eval_with_loss(model, val_loader, device, loss_fn)
        pred_v = (s_v >= 0.5).astype(int)
        _, _, f1_v, _ = precision_recall_fscore_support(
            y_v, pred_v, average="binary", pos_label=1, zero_division=0
        )
        auc_v = roc_auc_score(y_v, s_v) if len(np.unique(y_v)) > 1 else float("nan")
        history.append(dict(epoch=ep, tr_loss=tr_loss, va_loss=va_loss,
                            val_f1=f1_v, val_auc=auc_v))
        if verbose:
            print(f"  ep {ep:03d}  tr_loss={tr_loss:.4f}  va_loss={va_loss:.4f}  "
                  f"val F1={f1_v:.4f}  val AUC={auc_v:.4f}")

        if f1_v > best_f1:
            best_f1 = f1_v
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"  early stop at ep {ep} (best val F1 = {best_f1:.4f} @ ep {best_epoch})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_state, best_epoch


@torch.no_grad()
def _eval_with_loss(model, loader, device, loss_fn=None):
    model.eval()
    ys, ss, tot_loss, tot_n = [], [], 0.0, 0
    for xb, ab, yb in loader:
        xb = xb.to(device); ab = ab.to(device)
        logits = model(xb, ab)
        if loss_fn is not None:
            l = loss_fn(logits, yb.to(device).float())
            if torch.isfinite(l):
                tot_loss += l.item() * xb.size(0); tot_n += xb.size(0)
        ss.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(yb.numpy())
    avg = tot_loss / tot_n if (loss_fn is not None and tot_n > 0) else None
    return np.concatenate(ys), np.concatenate(ss), avg


@torch.no_grad()
def predict_scores(model, loader, device):
    """Return (y_true, y_score) for a torch model and dataloader."""
    y, s, _ = _eval_with_loss(model, loader, device, loss_fn=None)
    return y, s


# Encoder load / freeze helpers (Parts 5 and 6)

ENCODER_PREFIXES = ("stem.", "layer1.", "layer2.", "layer3.", "layer4.")


def encoder_state_dict(model: nn.Module) -> dict:
    """Return only the encoder (stem + 4 ResBlock stages) tensors."""
    return {k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if k.startswith(ENCODER_PREFIXES)}


def load_encoder(model: nn.Module, encoder_state: dict) -> int:
    """Copy encoder tensors into ``model`` (any non-encoder keys in
    ``encoder_state`` are ignored). Returns the count of tensors loaded.

    Raises ``RuntimeError`` if a tensor shape mismatches; that signals a
    bug at the call site (e.g. a different channel layout) so it should
    not be silently ignored.
    """
    target_sd = model.state_dict()
    n = 0
    for k, v in encoder_state.items():
        if not k.startswith(ENCODER_PREFIXES):
            continue
        if k not in target_sd:
            continue
        if target_sd[k].shape != v.shape:
            raise RuntimeError(
                f"encoder weight shape mismatch on {k}: "
                f"target {tuple(target_sd[k].shape)} vs source {tuple(v.shape)}"
            )
        target_sd[k] = v
        n += 1
    model.load_state_dict(target_sd)
    return n


def freeze_encoder(model: nn.Module, freeze: bool = True) -> None:
    for k, p in model.named_parameters():
        if k.startswith(ENCODER_PREFIXES):
            p.requires_grad = not freeze


def encoder_params(model: nn.Module):
    return [p for k, p in model.named_parameters() if k.startswith(ENCODER_PREFIXES)]


def head_params(model: nn.Module):
    return [p for k, p in model.named_parameters() if not k.startswith(ENCODER_PREFIXES)]


# Metrics

def compute_metrics(y_true, y_score, threshold=0.5):
    """Standard metric bundle for binary classification (mantle = positive class)."""
    y_true  = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred  = (y_score >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0,
    )
    auc = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) > 1 else float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if np.all(np.isfinite(y_score)):
        fpr, tpr, _ = roc_curve(y_true, y_score)
    else:
        fpr = np.array([0.0, 1.0]); tpr = np.array([0.0, 1.0])
    return dict(
        accuracy=acc, precision=p, recall=r, f1=f1, auc=auc,
        cm=cm, fpr=fpr, tpr=tpr, threshold=threshold,
    )


def print_metrics_row(name, m):
    print(f"  {name:30s}  acc={m['accuracy']:.4f}  prec={m['precision']:.4f}  "
          f"rec={m['recall']:.4f}  F1={m['f1']:.4f}  AUC={m['auc']:.4f}")


def print_metrics_table(results: dict, model_keys=None):
    """Print a compact table of metrics for a dict of {name: metrics_dict}."""
    keys = model_keys if model_keys is not None else list(results.keys())
    print(f"  {'model':30s}  {'acc':>6s}  {'prec':>6s}  {'rec':>6s}  {'F1':>6s}  {'AUC':>6s}")
    print("  " + "-" * 70)
    for k in keys:
        print_metrics_row(k, results[k])


def metrics_table_md(results: dict, model_keys=None) -> str:
    """Markdown table of metrics for ``results_summary.md``."""
    keys = model_keys if model_keys is not None else list(results.keys())
    lines = [
        "| model | accuracy | mantle precision | mantle recall | mantle F1 | AUC |",
        "|---|---|---|---|---|---|",
    ]
    for k in keys:
        m = results[k]
        lines.append(
            f"| {k} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {m['auc']:.4f} |"
        )
    return "\n".join(lines)


# Standardized plots

def plot_history(history, ax=None, title=None, best_epoch=None):
    """Train and validation loss curves on a single axis."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3.5))
    eps = [h["epoch"]   for h in history]
    tr  = [h["tr_loss"] for h in history]
    va  = [h["va_loss"] for h in history]
    ax.plot(eps, tr, marker="o", markersize=3, label="train")
    ax.plot(eps, va, marker="s", markersize=3, label="val")
    if best_epoch is not None and best_epoch > 0:
        ax.axvline(best_epoch, color="green", linestyle="--", linewidth=1.0,
                   label=f"best (ep {best_epoch})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("BCE loss (weighted)")
    if title:
        ax.set_title(title)
    ax.legend()
    return ax


def plot_roc(results, ax=None, title=None, model_keys=None):
    """Overlaid ROC curves. ``results`` is a dict of {name: metrics_dict}."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    keys = model_keys if model_keys is not None else list(results.keys())
    for k in keys:
        m = results[k]
        color = MODEL_COLORS.get(k)
        ax.plot(m["fpr"], m["tpr"], label=f"{k} (AUC={m['auc']:.3f})", color=color)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, linewidth=1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.005)
    if title:
        ax.set_title(title)
    ax.legend(loc="lower right")
    return ax


def plot_confusion(cm, ax=None, title=None, labels=CLASS_NAMES, normalize=False):
    """Confusion matrix heatmap with counts (and optional percentages)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.5, 3.5))
    cm = np.asarray(cm, dtype=int)
    total = cm.sum()
    pct = cm.astype(float) / max(total, 1) * 100
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    if title:
        ax.set_title(title)
    thresh = cm.max() / 2 if cm.max() > 0 else 1
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "black"
            label = f"{cm[i, j]}"
            if normalize:
                label += f"\n({pct[i, j]:.1f}%)"
            ax.text(j, i, label, ha="center", va="center", color=color, fontsize=10)
    ax.grid(False)
    return ax


def plot_confusion_grid(results, model_keys, suptitle=None, figsize=None):
    """One-row grid of confusion matrices, one per model."""
    n = len(model_keys)
    if figsize is None:
        figsize = (3.5 * n, 3.5)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    for ax, k in zip(axes, model_keys):
        plot_confusion(results[k]["cm"], ax=ax, title=k)
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    return fig, axes


def plot_history_grid(histories_by_model, best_epochs=None, figsize=None):
    """One-row grid of loss curves, one per model."""
    keys = list(histories_by_model.keys())
    n = len(keys)
    if figsize is None:
        figsize = (5 * n, 3.5)
    fig, axes = plt.subplots(1, n, figsize=figsize, sharey=True)
    if n == 1:
        axes = [axes]
    for ax, k in zip(axes, keys):
        be = (best_epochs or {}).get(k)
        plot_history(histories_by_model[k], ax=ax, title=k, best_epoch=be)
    fig.tight_layout()
    return fig, axes


def save_figure(fig, out_dir, name):
    """Save ``fig`` to ``out_dir/name.png`` (creates the directory)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path)
    return path


# 1D preprocessing helper (used by Part 2)

def preprocess_waveforms_1d(waveforms, valid_lengths, fs=FS, band=SN_FILT):
    """Bandpass + per-(event-station-pair) joint-peak normalize.

    Filtering is restricted to the valid (non-padded) region of each row.
    A single peak across all 3 components is used to scale that row so
    inter-component amplitude ratios are preserved.
    """
    from scipy.signal import butter, sosfiltfilt
    nyq = 0.5 * fs
    sos = butter(4, [band[0] / nyq, band[1] / nyq], btype="band", output="sos")
    out = np.zeros_like(waveforms, dtype=np.float32)
    n = waveforms.shape[0]
    for i in range(n):
        vl = int(valid_lengths[i])
        if vl < 30:
            continue
        filt = np.stack(
            [sosfiltfilt(sos, waveforms[i, c, :vl]) for c in range(3)], axis=0,
        ).astype(np.float32)
        peak = float(np.max(np.abs(filt)))
        if peak > 0:
            filt = filt / peak
        out[i, :, :vl] = filt
    return out


# Pipeline-side distribution plot (used by Part 1)

def plot_basic_distributions(distances, depths, magnitudes, labels, ax_titles=None,
                              figsize=(10, 7)):
    """Single 2x2 panel: distance, depth, magnitude, label counts."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    titles = ax_titles or ("Epicentral distance (km)", "Source depth (km)",
                            "Magnitude", "Class")
    axes[0, 0].hist(distances,  bins=40, color="#4c72b0", edgecolor="black", alpha=0.85)
    axes[0, 0].set_xlabel(titles[0]); axes[0, 0].set_ylabel("count")
    axes[0, 1].hist(depths,     bins=40, color="#55a868", edgecolor="black", alpha=0.85)
    axes[0, 1].set_xlabel(titles[1]); axes[0, 1].set_ylabel("count")
    axes[1, 0].hist(magnitudes, bins=30, color="#c44e52", edgecolor="black", alpha=0.85)
    axes[1, 0].set_xlabel(titles[2]); axes[1, 0].set_ylabel("count")

    uniq, counts = np.unique(labels, return_counts=True)
    name_map = {0: "crustal", 1: "mantle", 2: "uncertain"}
    names = [name_map.get(int(u), str(int(u))) for u in uniq]
    bars = axes[1, 1].bar(names, counts, color=["#4c72b0", "#dd8452", "#888888"][:len(uniq)])
    axes[1, 1].set_xlabel(titles[3]); axes[1, 1].set_ylabel("count")
    for b, c in zip(bars, counts):
        axes[1, 1].text(b.get_x() + b.get_width() / 2, b.get_height(), str(int(c)),
                        ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    return fig, axes
