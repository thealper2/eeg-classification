"""
EEG Brain Signal Classification with PyTorch
=============================================
Dataset  : Sleep-EDF Database Expanded (sleep-cassette subset)
Models   : 1D-CNN, LSTM/GRU, CNN+LSTM Hybrid, Transformer
Features : EDA, Preprocessing, Augmentation, Grid Search,
           K-Fold CV, Ensemble (hard/weighted voting), SHAP,
           TensorBoard, Early Stopping, LR Scheduling, Checkpointing

Usage
-----
    python main.py --data_dir /path/to/sleep-cassette
                                 --epochs 30
                                 --k_folds 5
                                 --device cuda
"""

# ─────────────────────────────────────────────
# 0. Imports & Global Setup
# ─────────────────────────────────────────────
from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
import os
import random
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# MNE for EDF reading
try:
    import mne

    mne.set_log_level("WARNING")
except ImportError as exc:
    raise ImportError("mne is required: pip install mne") from exc

# PyTorch
import torch
import torch.nn as nn
import torch.nn.functional as F

# Sklearn helpers
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

# SHAP (optional)
try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("shap not installed – explainability step will be skipped.")

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ─────────────────────────────────────────────
# 1. Constants & Configuration
# ─────────────────────────────────────────────

# Sleep stage mapping (AASM-like from Sleep-EDF annotations)
STAGE_MAP: Dict[str, int] = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 4,
    "Sleep stage R": 5,
    "Movement time": 6,
    "Sleep stage ?": -1,  # excluded
}
STAGE_LABELS: List[str] = ["W", "N1", "N2", "N3", "N4", "REM"]
N_CLASSES: int = len(STAGE_LABELS)

# EEG channels to extract (standard in Sleep-EDF)
EEG_CHANNELS: List[str] = [
    "EEG Fpz-Cz",
    #    "EEG Pz-Oz",
]
EPOCH_SEC: int = 30  # standard 30-second epoch
TARGET_FS: int = 100  # target sampling rate (Hz)
WINDOW_SIZE: int = TARGET_FS * EPOCH_SEC  # samples per epoch

# Output directories
OUT_DIR = Path("eeg_outputs")
CKPT_DIR = OUT_DIR / "checkpoints"
FIG_DIR = OUT_DIR / "figures"
LOG_DIR = OUT_DIR / "logs"
TB_DIR = OUT_DIR / "tensorboard"

# ─────────────────────────────────────────────
# 2. Logging Setup
# ─────────────────────────────────────────────


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Configure root logger with file + stream handlers."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"

    fmt = "%(asctime)s | %(levelname)-8s | %(message)s"
    handlers: List[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file),
    ]
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format=fmt,
        handlers=handlers,
    )
    logger = logging.getLogger(__name__)
    logger.info("Logging initialised → %s", log_file)
    return logger


# ─────────────────────────────────────────────
# 3. Reproducibility
# ─────────────────────────────────────────────


def set_seed(seed: int = 42) -> None:
    """Set random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


# ─────────────────────────────────────────────
# 4. Device Setup
# ─────────────────────────────────────────────


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Return the best available compute device."""
    if prefer_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(device)
        logging.getLogger(__name__).info(
            "GPU: %s | VRAM: %.1f GB", props.name, props.total_memory / 1e9
        )
    else:
        device = torch.device("cpu")
        logging.getLogger(__name__).info("Using CPU")
    return device


# ─────────────────────────────────────────────
# 5. Data Loading
# ─────────────────────────────────────────────


def find_edf_pairs(data_dir: Union[str, Path]) -> List[Tuple[Path, Path]]:
    """
    Discover matched PSG / Hypnogram EDF file pairs in *data_dir*.

    Parameters
    ----------
    data_dir : path to sleep-cassette directory

    Returns
    -------
    List of (psg_path, hypnogram_path) tuples
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    psg_files = sorted(data_dir.glob("*PSG.edf"))
    hyp_files = sorted(data_dir.glob("*Hypnogram.edf"))

    if not psg_files:
        raise FileNotFoundError(f"No *PSG.edf files found in {data_dir}")
    if not hyp_files:
        raise FileNotFoundError(f"No *Hypnogram.edf files found in {data_dir}")

    # Match by subject prefix (first 7 chars e.g. "SC4001E")
    hyp_map = {f.name[:7]: f for f in hyp_files}
    pairs: List[Tuple[Path, Path]] = []
    for psg in psg_files:
        prefix = psg.name[:7]
        if prefix in hyp_map:
            pairs.append((psg, hyp_map[prefix]))
        else:
            logging.getLogger(__name__).warning(
                "No hypnogram match for %s – skipping", psg.name
            )

    logging.getLogger(__name__).info("Found %d valid PSG/Hypnogram pairs", len(pairs))
    return pairs


def load_single_recording(
    psg_path: Path,
    hyp_path: Path,
    channels: List[str] = EEG_CHANNELS,
    epoch_sec: int = EPOCH_SEC,
    target_fs: int = TARGET_FS,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Load one PSG + Hypnogram pair and return epoched EEG signals with labels.

    Parameters
    ----------
    psg_path   : path to *PSG.edf
    hyp_path   : path to *Hypnogram.edf
    channels   : EEG channel names to extract
    epoch_sec  : epoch duration in seconds
    target_fs  : target sampling rate

    Returns
    -------
    (X, y) where X.shape = (n_epochs, n_channels, window_size)
             and y.shape = (n_epochs,) with integer class labels,
    or None if file is corrupt / no valid epochs.
    """
    logger = logging.getLogger(__name__)
    try:
        # ── Load PSG ──────────────────────────────────────────────
        raw = mne.io.read_raw_edf(str(psg_path), preload=True, verbose=False)

        # Select available channels
        available = [c for c in channels if c in raw.ch_names]
        if not available:
            logger.warning("%s: none of %s found; skipping", psg_path.name, channels)
            return None
        raw.pick_channels(available)

        # Resample if needed
        if int(raw.info["sfreq"]) != target_fs:
            raw.resample(target_fs, verbose=False)

        # ── Load Hypnogram ────────────────────────────────────────
        ann = mne.read_annotations(str(hyp_path))
        raw.set_annotations(ann, verbose=False)

        # Create fixed-length epochs aligned to annotations
        events, event_id = mne.events_from_annotations(
            raw,
            event_id=lambda desc: STAGE_MAP.get(desc, -1),
            verbose=False,
        )

        # Filter out unknown / movement stages
        valid_mask = (events[:, 2] >= 0) & (events[:, 2] <= 5)
        events = events[valid_mask]
        if len(events) == 0:
            logger.warning("%s: no valid events after filtering", psg_path.name)
            return None

        epochs = mne.Epochs(
            raw,
            events,
            tmin=0.0,
            tmax=epoch_sec - 1.0 / target_fs,
            baseline=None,
            preload=True,
            verbose=False,
        )
        X = epochs.get_data()  # (n_epochs, n_channels, n_times)
        y = epochs.events[:, 2]  # integer labels

        # Ensure fixed window size
        expected = int(epoch_sec * target_fs)
        if X.shape[2] != expected:
            X = X[:, :, :expected]

        return X.astype(np.float32), y.astype(np.int64)

    except Exception as exc:
        logger.error("Failed to load %s: %s", psg_path.name, exc)
        return None


def load_dataset(
    data_dir: Union[str, Path],
    max_subjects: int = 0,
    channels: List[str] = EEG_CHANNELS,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load all subjects from *data_dir* and concatenate.

    Parameters
    ----------
    data_dir      : directory containing EDF files
    max_subjects  : limit number of subjects (0 = all)
    channels      : EEG channels to extract

    Returns
    -------
    X : (N, C, T) float32 array
    y : (N,)      int64 array
    subject_ids   : list of subject IDs per epoch
    """
    logger = logging.getLogger(__name__)
    pairs = find_edf_pairs(data_dir)
    if max_subjects > 0:
        pairs = pairs[:max_subjects]

    all_X, all_y, all_ids = [], [], []
    for psg_path, hyp_path in pairs:
        result = load_single_recording(psg_path, hyp_path, channels=channels)
        if result is None:
            continue
        Xs, ys = result
        all_X.append(Xs)
        all_y.append(ys)
        all_ids.extend([psg_path.stem[:7]] * len(ys))

    if not all_X:
        raise RuntimeError("No valid recordings loaded. Check your data directory.")

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    logger.info(
        "Dataset loaded: %d epochs | %d channels | %d classes",
        X.shape[0],
        X.shape[1],
        len(np.unique(y)),
    )
    return X, y, all_ids


# ─────────────────────────────────────────────
# 6. EDA
# ─────────────────────────────────────────────


def plot_class_distribution(y: np.ndarray, save_dir: Path) -> None:
    """Bar chart of sleep-stage distribution with imbalance annotation."""
    save_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter(y.tolist())
    labels = [STAGE_LABELS[i] for i in sorted(counts)]
    values = [counts[i] for i in sorted(counts)]
    total = sum(values)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=sns.color_palette("Set2", len(labels)))
    ax.set_title("Sleep Stage Distribution (Class Imbalance)")
    ax.set_xlabel("Sleep Stage")
    ax.set_ylabel("Epoch Count")
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 20,
            f"{v}\n({100 * v / total:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    fig.savefig(save_dir / "class_distribution.png", dpi=150)
    plt.close(fig)


def plot_sample_hypnogram(
    y: np.ndarray, subject_ids: List[str], save_dir: Path, n_subjects: int = 2
) -> None:
    """Plot example hypnograms for the first N subjects."""
    save_dir.mkdir(parents=True, exist_ok=True)
    unique_subs = list(dict.fromkeys(subject_ids))[:n_subjects]
    ids_arr = np.array(subject_ids)

    fig, axes = plt.subplots(n_subjects, 1, figsize=(12, 3 * n_subjects))
    if n_subjects == 1:
        axes = [axes]
    for ax, sub in zip(axes, unique_subs):
        mask = ids_arr == sub
        stages = y[mask]
        ax.step(range(len(stages)), stages, where="post")
        ax.set_yticks(range(N_CLASSES))
        ax.set_yticklabels(STAGE_LABELS)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Stage")
        ax.set_title(f"Hypnogram – {sub}")
        ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(save_dir / "sample_hypnograms.png", dpi=150)
    plt.close(fig)


def plot_signal_samples(
    X: np.ndarray, y: np.ndarray, save_dir: Path, fs: int = TARGET_FS
) -> None:
    """Plot one raw EEG epoch per sleep stage."""
    save_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(X.shape[2]) / fs

    fig, axes = plt.subplots(N_CLASSES, 1, figsize=(12, 3 * N_CLASSES), sharex=True)
    for stage_idx, ax in enumerate(axes):
        idxs = np.where(y == stage_idx)[0]
        if len(idxs) == 0:
            ax.set_title(f"{STAGE_LABELS[stage_idx]} – no samples")
            continue
        sample = X[idxs[0], 0]  # first channel
        ax.plot(t, sample, lw=0.6, color=sns.color_palette("Set1")[stage_idx])
        ax.set_title(f"{STAGE_LABELS[stage_idx]}")
        ax.set_ylabel("μV")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("EEG Signal Samples per Sleep Stage", y=1.01)
    plt.tight_layout()
    fig.savefig(save_dir / "signal_samples.png", dpi=150)
    plt.close(fig)


def plot_channel_correlation(X: np.ndarray, save_dir: Path) -> None:
    """Correlation heatmap between EEG channels (average across epochs)."""
    if X.shape[1] < 2:
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    # Average signal per epoch → (N, C)
    mean_per_epoch = X.mean(axis=2)
    corr = np.corrcoef(mean_per_epoch.T)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        ax=ax,
        xticklabels=EEG_CHANNELS[: X.shape[1]],
        yticklabels=EEG_CHANNELS[: X.shape[1]],
    )
    ax.set_title("Channel Correlation")
    plt.tight_layout()
    fig.savefig(save_dir / "channel_correlation.png", dpi=150)
    plt.close(fig)


def run_eda(
    X: np.ndarray, y: np.ndarray, subject_ids: List[str], save_dir: Path
) -> None:
    """Run all EDA plots."""
    logger = logging.getLogger(__name__)
    logger.info("Running EDA …")
    plot_class_distribution(y, save_dir)
    plot_sample_hypnogram(y, subject_ids, save_dir)
    plot_signal_samples(X, y, save_dir)
    plot_channel_correlation(X, save_dir)
    logger.info("EDA figures saved to %s", save_dir)


# ─────────────────────────────────────────────
# 7. Preprocessing & Augmentation
# ─────────────────────────────────────────────


def normalize_signals(X: np.ndarray) -> np.ndarray:
    """
    Z-score normalisation per epoch per channel.

    Parameters
    ----------
    X : (N, C, T) float32

    Returns
    -------
    X_norm : (N, C, T) float32
    """
    mean = X.mean(axis=2, keepdims=True)
    std = X.std(axis=2, keepdims=True) + 1e-8
    return (X - mean) / std


def augment_noise(X: np.ndarray, snr_db: float = 20.0) -> np.ndarray:
    """Add Gaussian noise at given SNR (dB)."""
    signal_power = (X**2).mean(axis=2, keepdims=True)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.randn(*X.shape).astype(np.float32) * np.sqrt(noise_power)
    return X + noise


def augment_scale(X: np.ndarray, low: float = 0.8, high: float = 1.2) -> np.ndarray:
    """Random amplitude scaling per epoch."""
    scale = np.random.uniform(low, high, size=(X.shape[0], 1, 1)).astype(np.float32)
    return X * scale


def augment_time_shift(X: np.ndarray, max_shift: int = 50) -> np.ndarray:
    """Random circular time shift."""
    shifts = np.random.randint(-max_shift, max_shift + 1, size=X.shape[0])
    return np.stack([np.roll(x, s, axis=-1) for x, s in zip(X, shifts)])


def apply_augmentation(
    X: np.ndarray,
    noise: bool = True,
    scale: bool = True,
    time_shift: bool = False,
) -> np.ndarray:
    """Apply optional augmentation pipeline to a batch."""
    if noise:
        X = augment_noise(X)
    if scale:
        X = augment_scale(X)
    if time_shift:
        X = augment_time_shift(X)
    return X


# ─────────────────────────────────────────────
# 8. Class Weight Computation
# ─────────────────────────────────────────────

WeightMethod = str  # literal type alias

WEIGHT_METHODS: Tuple[str, ...] = (
    "sqrt_inverse",  # default: 1 / sqrt(freq)
    "inverse",  # 1 / freq
    "effective",  # (1 - beta^n) / (1 - beta)
    "uniform",  # equal weights
)


def compute_class_weights(
    y: np.ndarray,
    method: WeightMethod = "sqrt_inverse",
    beta: float = 0.9999,
) -> torch.Tensor:
    """
    Compute per-class loss weights.

    Parameters
    ----------
    y      : integer label array
    method : one of WEIGHT_METHODS
    beta   : smoothing factor for 'effective' method

    Returns
    -------
    weights : Tensor of shape (n_classes,)
    """
    counts = np.bincount(y, minlength=N_CLASSES).astype(float)
    counts = np.where(counts == 0, 1.0, counts)  # avoid zero division

    if method == "sqrt_inverse":
        w = 1.0 / np.sqrt(counts)
    elif method == "inverse":
        w = 1.0 / counts
    elif method == "effective":
        w = (1.0 - beta) / (1.0 - beta**counts)
    elif method == "uniform":
        w = np.ones(N_CLASSES)
    else:
        raise ValueError(
            f"Unknown weight method: {method}. Choose from {WEIGHT_METHODS}"
        )

    w = w / w.sum() * N_CLASSES  # normalize so weights sum to N_CLASSES
    return torch.tensor(w, dtype=torch.float32)


# ─────────────────────────────────────────────
# 9. PyTorch Dataset
# ─────────────────────────────────────────────


class EEGDataset(Dataset):
    """Minimal PyTorch Dataset wrapping (X, y) numpy arrays."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        augment: bool = False,
        aug_noise: bool = True,
        aug_scale: bool = True,
        aug_shift: bool = False,
    ) -> None:
        assert len(X) == len(y), "X and y must have same length"
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))
        self.augment = augment
        self.aug_noise = aug_noise
        self.aug_scale = aug_scale
        self.aug_shift = aug_shift

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx].numpy()
        if self.augment:
            x = apply_augmentation(
                x[np.newaxis], self.aug_noise, self.aug_scale, self.aug_shift
            )[0]
        return torch.tensor(x, dtype=torch.float32), self.y[idx]


def make_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 64,
    augment: bool = True,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Create train/val DataLoaders with optional weighted sampling."""
    train_ds = EEGDataset(X_train, y_train, augment=augment)
    val_ds = EEGDataset(X_val, y_val, augment=False)

    # Weighted sampler to handle class imbalance during training
    counts = np.bincount(y_train, minlength=N_CLASSES).astype(float)
    counts = np.where(counts == 0, 1.0, counts)
    sample_weights = torch.tensor(
        [1.0 / counts[label] for label in y_train], dtype=torch.float32
    )
    sampler = WeightedRandomSampler(
        sample_weights, len(sample_weights), replacement=True
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


# ─────────────────────────────────────────────
# 10. Model Definitions
# ─────────────────────────────────────────────


def _conv_block(
    in_ch: int, out_ch: int, kernel: int = 7, pool: int = 2
) -> nn.Sequential:
    """Reusable 1D conv → BN → ReLU → Pool block."""
    return nn.Sequential(
        nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2),
        nn.BatchNorm1d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(pool),
    )


# ── Model 1: 1D-CNN ──────────────────────────────────────────────────────────


def build_cnn1d(
    in_channels: int,
    n_classes: int = N_CLASSES,
    filters: Tuple[int, ...] = (32, 64, 128),
    dropout: float = 0.3,
    window: int = WINDOW_SIZE,
) -> nn.Module:
    """
    Three-layer 1D Convolutional Network.

    Parameters
    ----------
    in_channels : number of EEG channels
    n_classes   : output classes
    filters     : channel sizes for each conv block
    dropout     : dropout probability
    window      : input time steps
    """
    layers: List[nn.Module] = []
    prev = in_channels
    t = window
    for f in filters:
        layers.append(_conv_block(prev, f))
        prev = f
        t = t // 2  # MaxPool stride=2

    class CNN1D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(*layers)
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(prev * t, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(128, n_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T)
            return self.head(self.encoder(x))

    return CNN1D()


# ── Model 2: LSTM / GRU ──────────────────────────────────────────────────────


def build_lstm(
    in_channels: int,
    n_classes: int = N_CLASSES,
    hidden: int = 128,
    n_layers: int = 2,
    dropout: float = 0.3,
    cell: str = "lstm",  # "lstm" | "gru"
) -> nn.Module:
    """
    Bidirectional LSTM or GRU classifier.

    The input (B, C, T) is treated as sequence of length T with C features.
    """
    RNN = nn.LSTM if cell.lower() == "lstm" else nn.GRU

    class RecurrentNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rnn = RNN(
                input_size=in_channels,
                hidden_size=hidden,
                num_layers=n_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if n_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden * 2, n_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, C, T) → permute to (B, T, C) for RNN
            out, _ = self.rnn(x.permute(0, 2, 1))
            return self.head(out[:, -1, :])  # last time-step

    return RecurrentNet()


# ── Model 3: CNN + LSTM Hybrid ───────────────────────────────────────────────


def build_cnn_lstm(
    in_channels: int,
    n_classes: int = N_CLASSES,
    cnn_filters: Tuple[int, ...] = (32, 64),
    rnn_hidden: int = 128,
    dropout: float = 0.3,
) -> nn.Module:
    """
    CNN feature extractor feeding a bidirectional LSTM.
    """

    class CNNLSTMNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            prev, layers = in_channels, []
            for f in cnn_filters:
                layers.append(_conv_block(prev, f, kernel=7, pool=2))
                prev = f
            self.cnn = nn.Sequential(*layers)
            self.rnn = nn.LSTM(prev, rnn_hidden, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(rnn_hidden * 2, n_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.cnn(x)  # (B, C', T')
            feat = feat.permute(0, 2, 1)  # (B, T', C')
            out, _ = self.rnn(feat)
            return self.head(out[:, -1, :])

    return CNNLSTMNet()


# ── Model 4: Transformer ─────────────────────────────────────────────────────


def build_transformer(
    in_channels: int,
    n_classes: int = N_CLASSES,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 2,
    dropout: float = 0.1,
    window: int = WINDOW_SIZE,
) -> nn.Module:
    """
    Patch-based Transformer for EEG classification.
    Splits the signal into non-overlapping patches, projects them to d_model,
    adds learnable positional embedding, and applies Transformer encoder blocks.
    """
    patch_size = 50  # samples per patch

    class EEGTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            n_patches = window // patch_size
            self.patch_embed = nn.Linear(in_channels * patch_size, d_model)
            self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, d_model))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
            self.head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, n_classes),
            )
            self.n_patches = n_patches
            self.patch_size = patch_size
            self.in_channels = in_channels

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, C, T)
            B = x.shape[0]
            # Reshape to patches: (B, n_patches, C * patch_size)
            x_p = x[:, :, : self.n_patches * self.patch_size]
            x_p = x_p.reshape(B, self.in_channels, self.n_patches, self.patch_size)
            x_p = x_p.permute(0, 2, 1, 3).reshape(B, self.n_patches, -1)
            tok = self.patch_embed(x_p) + self.pos_embed
            enc = self.encoder(tok)
            return self.head(enc.mean(dim=1))  # global average pooling

    return EEGTransformer()


# Registry of model builder functions
MODEL_BUILDERS: Dict[str, Any] = {
    "cnn1d": build_cnn1d,
    "lstm": build_lstm,
    "cnn_lstm": build_cnn_lstm,
    "transformer": build_transformer,
}


def build_model(name: str, in_channels: int, **kwargs: Any) -> nn.Module:
    """Instantiate a model by name."""
    if name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_BUILDERS)}")
    return MODEL_BUILDERS[name](in_channels=in_channels, **kwargs)


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
# 11. Training Utilities
# ─────────────────────────────────────────────


class EarlyStopping:
    """Stop training when monitored metric stops improving."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best: float = -np.inf
        self.counter: int = 0
        self.should_stop: bool = False

    def __call__(self, score: float) -> None:
        if score > self.best + self.min_delta:
            self.best = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Train for one epoch.

    Returns
    -------
    (avg_loss, balanced_accuracy)
    """
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_targets.extend(y_batch.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    bal_acc = balanced_accuracy_score(all_targets, all_preds)
    return avg_loss, bal_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Evaluate model on a DataLoader.

    Returns
    -------
    (avg_loss, balanced_accuracy, all_preds, all_targets)
    """
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_targets.extend(y_batch.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    preds = np.array(all_preds)
    targets = np.array(all_targets)
    bal_acc = balanced_accuracy_score(targets, preds)
    return avg_loss, bal_acc, preds, targets


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return balanced_accuracy, precision, recall, f1-macro."""
    return {
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


# ─────────────────────────────────────────────
# 12. Full Training Loop
# ─────────────────────────────────────────────


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    class_weights: Optional[torch.Tensor] = None,
    checkpoint_path: Optional[Path] = None,
    writer: Optional[SummaryWriter] = None,
    run_tag: str = "model",
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """
    Full training loop with early stopping, LR scheduling, and checkpointing.

    Parameters
    ----------
    model            : PyTorch model to train
    train_loader     : training DataLoader
    val_loader       : validation DataLoader
    device           : compute device
    epochs           : maximum number of epochs
    lr               : initial learning rate
    weight_decay     : L2 regularisation
    patience         : early-stopping patience (epochs)
    class_weights    : optional class weights for CrossEntropy
    checkpoint_path  : if given, save best model here
    writer           : optional TensorBoard SummaryWriter
    run_tag          : identifier for TensorBoard curves

    Returns
    -------
    (best_model, history) where history contains lists of per-epoch metrics
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01
    )
    stopper = EarlyStopping(patience=patience)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_bacc": [],
        "val_bacc": [],
    }
    best_state = copy.deepcopy(model.state_dict())
    best_bacc = -np.inf

    for epoch in range(1, epochs + 1):
        t_loss, t_bacc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        v_loss, v_bacc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["train_bacc"].append(t_bacc)
        history["val_bacc"].append(v_bacc)

        if writer:
            writer.add_scalars(
                f"{run_tag}/loss", {"train": t_loss, "val": v_loss}, epoch
            )
            writer.add_scalars(
                f"{run_tag}/bacc", {"train": t_bacc, "val": v_bacc}, epoch
            )
            writer.add_scalar(f"{run_tag}/lr", optimizer.param_groups[0]["lr"], epoch)

        if v_bacc > best_bacc:
            best_bacc = v_bacc
            best_state = copy.deepcopy(model.state_dict())
            if checkpoint_path:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, checkpoint_path)

        stopper(v_bacc)
        if epoch % 5 == 0 or epoch == epochs:
            logging.getLogger(__name__).info(
                "[%s] Epoch %3d/%d | TrLoss %.4f TrBAcc %.4f | VaLoss %.4f VaBAcc %.4f",
                run_tag,
                epoch,
                epochs,
                t_loss,
                t_bacc,
                v_loss,
                v_bacc,
            )
        if stopper.should_stop:
            logging.getLogger(__name__).info(
                "[%s] Early stopping at epoch %d", run_tag, epoch
            )
            break

    model.load_state_dict(best_state)
    return model, history


# ─────────────────────────────────────────────
# 13. Grid Search
# ─────────────────────────────────────────────

GRID_MEDIUM: Dict[str, Any] = {
    "lr": [1e-3, 5e-4],
    "batch_size": [64, 128],
    "dropout": [0.2, 0.4],
    "weight_method": ["sqrt_inverse", "inverse"],
}


def grid_search(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    in_channels: int,
    device: torch.device,
    grid: Dict[str, Any] = GRID_MEDIUM,
    epochs: int = 10,
) -> Tuple[Dict[str, Any], float]:
    """
    Exhaustive grid search for a given model architecture.

    Parameters
    ----------
    model_name  : key in MODEL_BUILDERS
    X_train/y_train : training data
    X_val/y_val     : validation data
    in_channels : number of EEG channels
    device      : compute device
    grid        : hyperparameter grid dict
    epochs      : epochs per configuration

    Returns
    -------
    (best_params, best_val_bacc)
    """
    logger = logging.getLogger(__name__)
    keys = list(grid.keys())
    combos = list(itertools.product(*[grid[k] for k in keys]))
    logger.info("Grid search for %s: %d configurations", model_name, len(combos))

    best_params: Dict[str, Any] = {}
    best_bacc: float = -np.inf

    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        logger.info("  Config %d/%d: %s", i + 1, len(combos), params)

        w = compute_class_weights(y_train, method=params["weight_method"])
        train_ld, val_ld = make_dataloaders(
            X_train, y_train, X_val, y_val, batch_size=params["batch_size"]
        )
        model = build_model(model_name, in_channels, dropout=params["dropout"])
        model, hist = train_model(
            model,
            train_ld,
            val_ld,
            device,
            epochs=epochs,
            lr=params["lr"],
            class_weights=w,
            patience=5,
        )
        _, v_bacc, _, _ = evaluate(
            model, val_ld, nn.CrossEntropyLoss(weight=w.to(device)), device
        )
        if v_bacc > best_bacc:
            best_bacc = v_bacc
            best_params = params

    logger.info(
        "Best params for %s: %s → val_bacc=%.4f", model_name, best_params, best_bacc
    )
    return best_params, best_bacc


# ─────────────────────────────────────────────
# 14. K-Fold Cross Validation
# ─────────────────────────────────────────────


def kfold_cv(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    best_params: Dict[str, Any],
    in_channels: int,
    device: torch.device,
    k: int = 5,
    epochs: int = 30,
) -> Tuple[List[Dict[str, float]], List[np.ndarray], List[np.ndarray]]:
    """
    K-Fold stratified cross-validation.

    Returns
    -------
    fold_metrics : list of metric dicts per fold
    all_preds    : list of prediction arrays per fold
    all_targets  : list of target arrays per fold
    """
    logger = logging.getLogger(__name__)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    fold_metrics, fold_preds, fold_targets = [], [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        logger.info("[%s] Fold %d/%d", model_name, fold, k)
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]

        X_tr = normalize_signals(X_tr)
        X_va = normalize_signals(X_va)

        w = compute_class_weights(
            y_tr, method=best_params.get("weight_method", "sqrt_inverse")
        )
        train_ld, val_ld = make_dataloaders(
            X_tr, y_tr, X_va, y_va, batch_size=best_params.get("batch_size", 64)
        )
        model = build_model(
            model_name, in_channels, dropout=best_params.get("dropout", 0.3)
        )
        ckpt = CKPT_DIR / f"{model_name}_fold{fold}.pt"
        model, _ = train_model(
            model,
            train_ld,
            val_ld,
            device,
            epochs=epochs,
            lr=best_params.get("lr", 1e-3),
            class_weights=w,
            checkpoint_path=ckpt,
            patience=7,
            run_tag=f"{model_name}_fold{fold}",
        )
        _, _, preds, targets = evaluate(
            model, val_ld, nn.CrossEntropyLoss(weight=w.to(device)), device
        )
        metrics = compute_metrics(targets, preds)
        fold_metrics.append(metrics)
        fold_preds.append(preds)
        fold_targets.append(targets)
        logger.info(
            "  Fold %d metrics: %s", fold, {k: f"{v:.4f}" for k, v in metrics.items()}
        )

    return fold_metrics, fold_preds, fold_targets


# ─────────────────────────────────────────────
# 15. Ensemble
# ─────────────────────────────────────────────


@torch.no_grad()
def get_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return softmax probabilities and true labels for a DataLoader."""
    model.eval()
    all_probs, all_targets = [], []
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        logits = model(X_batch)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_targets.extend(y_batch.numpy())
    return np.concatenate(all_probs, axis=0), np.array(all_targets)


def ensemble_vote(
    prob_list: List[np.ndarray],
    weights: Optional[np.ndarray] = None,
    method: str = "weighted",  # "weighted" | "hard"
) -> np.ndarray:
    """
    Combine per-model probability arrays.

    Parameters
    ----------
    prob_list : list of (N, C) arrays
    weights   : model weights for weighted voting
    method    : 'weighted' or 'hard'

    Returns
    -------
    final predictions (N,)
    """
    if method == "weighted":
        if weights is None:
            weights = np.ones(len(prob_list))
        weights = np.array(weights, dtype=float)
        weights /= weights.sum()
        avg_prob = sum(w * p for w, p in zip(weights, prob_list))
        return avg_prob.argmax(axis=1)
    elif method == "hard":
        votes = np.stack([p.argmax(1) for p in prob_list], axis=1)
        return np.apply_along_axis(
            lambda x: np.bincount(x, minlength=N_CLASSES).argmax(), 1, votes
        )
    else:
        raise ValueError(f"Unknown voting method: {method}")


def run_ensemble(
    model_names: List[str],
    X_val: np.ndarray,
    y_val: np.ndarray,
    best_params_map: Dict[str, Dict[str, Any]],
    in_channels: int,
    device: torch.device,
    k_values: Tuple[int, ...] = (3, 5),
) -> pd.DataFrame:
    """
    Load best checkpoints, collect probabilities, run ensemble evaluation.

    Parameters
    ----------
    model_names      : models to ensemble
    X_val / y_val    : holdout data
    best_params_map  : dict of best params per model
    in_channels      : EEG channel count
    device           : compute device
    k_values         : fold counts to experiment with

    Returns
    -------
    DataFrame comparing ensemble configurations
    """
    logger = logging.getLogger(__name__)
    val_ds = EEGDataset(normalize_signals(X_val), y_val)
    val_ld = DataLoader(val_ds, batch_size=128, shuffle=False)

    rows = []
    for k in k_values:
        prob_list, weight_list = [], []
        for mn in model_names:
            # Load the fold-1 checkpoint as proxy best model
            ckpt = CKPT_DIR / f"{mn}_fold1.pt"
            if not ckpt.exists():
                logger.warning("Checkpoint not found: %s", ckpt)
                continue
            params = best_params_map.get(mn, {})
            model = build_model(mn, in_channels, dropout=params.get("dropout", 0.3))
            model.load_state_dict(torch.load(ckpt, map_location=device))
            model = model.to(device)
            probs, targets = get_probabilities(model, val_ld, device)
            prob_list.append(probs)
            # Weight by balanced accuracy on validation
            acc = balanced_accuracy_score(targets, probs.argmax(1))
            weight_list.append(acc)

        if not prob_list:
            continue

        for voting in ("weighted", "hard"):
            w = np.array(weight_list) if voting == "weighted" else None
            preds = ensemble_vote(prob_list, weights=w, method=voting)
            metrics = compute_metrics(targets, preds)
            rows.append(
                {
                    "k": k,
                    "voting": voting,
                    "n_models": len(prob_list),
                    **metrics,
                }
            )
            logger.info(
                "Ensemble k=%d %s: %s",
                k,
                voting,
                {kk: f"{v:.4f}" for kk, v in metrics.items()},
            )

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# 16. Visualization
# ─────────────────────────────────────────────


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, title: str, save_path: Path
) -> None:
    """Normalised confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=range(N_CLASSES), normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=STAGE_LABELS,
        yticklabels=STAGE_LABELS,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_curves(
    history: Dict[str, List[float]], title: str, save_path: Path
) -> None:
    """Loss and balanced-accuracy training / validation curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"], label="Val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax2.plot(history["train_bacc"], label="Train")
    ax2.plot(history["val_bacc"], label="Val")
    ax2.set_title("Balanced Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    fig.suptitle(title)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_per_class_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, title: str, save_path: Path
) -> None:
    """Per-class precision, recall, F1 bar chart."""
    report = classification_report(
        y_true,
        y_pred,
        labels=range(N_CLASSES),
        target_names=STAGE_LABELS,
        output_dict=True,
        zero_division=0,
    )
    metrics_df = pd.DataFrame({stage: report[stage] for stage in STAGE_LABELS}).T[
        ["precision", "recall", "f1-score"]
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    metrics_df.plot(kind="bar", ax=ax, colormap="Set2", edgecolor="black")
    ax.set_title(title)
    ax.set_xticklabels(STAGE_LABELS, rotation=0)
    ax.set_ylim(0, 1.1)
    ax.legend(loc="lower right")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_model_comparison(results: pd.DataFrame, save_path: Path) -> None:
    """Grouped bar chart comparing model performance."""
    fig, ax = plt.subplots(figsize=(10, 5))
    metric_cols = ["balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"]
    available = [c for c in metric_cols if c in results.columns]
    x = np.arange(len(results))
    w = 0.2
    for i, col in enumerate(available):
        ax.bar(x + i * w, results[col], width=w, label=col)
    ax.set_xticks(x + w * (len(available) - 1) / 2)
    ax.set_xticklabels(results.get("model", results.index), rotation=15)
    ax.set_ylim(0, 1.1)
    ax.legend(loc="lower right")
    ax.set_title("Model Comparison")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_ensemble_comparison(ens_df: pd.DataFrame, save_path: Path) -> None:
    """Visualise ensemble configurations sorted by f1_macro."""
    if ens_df.empty:
        return
    ens_df = ens_df.sort_values("f1_macro", ascending=False)
    ens_df["config"] = ens_df.apply(lambda r: f"k={r['k']} {r['voting']}", axis=1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ens_df.plot(
        x="config",
        y=["balanced_accuracy", "f1_macro"],
        kind="bar",
        ax=ax,
        colormap="tab10",
    )
    ax.set_title("Ensemble Configuration Comparison")
    ax.set_xticklabels(ens_df["config"], rotation=15)
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ─────────────────────────────────────────────
# 17. SHAP Explainability
# ─────────────────────────────────────────────


def run_shap_analysis(
    model: nn.Module,
    X_bg: np.ndarray,
    X_explain: np.ndarray,
    device: torch.device,
    save_dir: Path,
    n_background: int = 50,
    n_explain: int = 20,
) -> None:
    """
    Compute SHAP values for the best model and save a summary plot.

    Uses DeepExplainer which works for most PyTorch models.

    Parameters
    ----------
    model      : trained PyTorch model (in eval mode)
    X_bg       : background data array (N, C, T)
    X_explain  : data to explain (M, C, T)
    device     : compute device
    save_dir   : output directory for figures
    """
    if not SHAP_AVAILABLE:
        logging.getLogger(__name__).warning(
            "SHAP not installed – skipping explainability."
        )
        return

    logger = logging.getLogger(__name__)
    logger.info("Running SHAP analysis …")
    save_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    # Sub-sample for speed
    bg = torch.tensor(normalize_signals(X_bg[:n_background]), dtype=torch.float32).to(
        device
    )
    expl = torch.tensor(
        normalize_signals(X_explain[:n_explain]), dtype=torch.float32
    ).to(device)

    try:
        explainer = shap.DeepExplainer(model, bg)
        shap_vals = explainer.shap_values(expl)  # list of (N, C, T) per class

        # Mean absolute SHAP across classes and samples
        mean_abs = np.mean(
            [np.abs(sv).mean(axis=(0, 2)) for sv in shap_vals], axis=0
        )  # (C,)

        fig, ax = plt.subplots(figsize=(6, 4))
        ch_names = EEG_CHANNELS[: len(mean_abs)]
        ax.barh(ch_names, mean_abs, color=sns.color_palette("Set2"))
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title("SHAP Feature Importance (by Channel)")
        plt.tight_layout()
        fig.savefig(save_dir / "shap_feature_importance.png", dpi=150)
        plt.close(fig)
        logger.info("SHAP figure saved.")
    except Exception as exc:
        logger.error("SHAP analysis failed: %s", exc)


# ─────────────────────────────────────────────
# 18. Main Pipeline
# ─────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="EEG Sleep Stage Classification Pipeline"
    )
    parser.add_argument(
        "--data_dir", type=str, required=True, help="Path to sleep-cassette directory"
    )
    parser.add_argument(
        "--max_subjects", type=int, default=10, help="Max subjects to load (0 = all)"
    )
    parser.add_argument(
        "--epochs", type=int, default=30, help="Training epochs per model"
    )
    parser.add_argument(
        "--gs_epochs", type=int, default=10, help="Epochs during grid search"
    )
    parser.add_argument("--k_folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", type=str, default="auto", help="'auto', 'cuda', or 'cpu'"
    )
    parser.add_argument(
        "--weight_method",
        type=str,
        default="sqrt_inverse",
        choices=list(WEIGHT_METHODS),
        help="Class weight strategy",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_BUILDERS.keys()),
        choices=list(MODEL_BUILDERS.keys()),
        help="Models to train",
    )
    parser.add_argument("--no_eda", action="store_true", help="Skip EDA plots")
    parser.add_argument("--no_shap", action="store_true", help="Skip SHAP analysis")
    parser.add_argument("--log_level", type=str, default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Setup ──────────────────────────────────────────────────────────────
    logger = setup_logging(args.log_level)
    set_seed(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = get_device(prefer_gpu=True)
    else:
        device = torch.device(args.device)

    writer = SummaryWriter(log_dir=str(TB_DIR))

    # ── Data Loading ───────────────────────────────────────────────────────
    logger.info("Loading dataset from %s …", args.data_dir)
    X, y, subject_ids = load_dataset(args.data_dir, max_subjects=args.max_subjects)
    in_channels = X.shape[1]
    logger.info(
        "X shape: %s | y shape: %s | unique labels: %s", X.shape, y.shape, np.unique(y)
    )

    # ── EDA ────────────────────────────────────────────────────────────────
    if not args.no_eda:
        run_eda(X, y, subject_ids, FIG_DIR / "eda")

    # ── Train / Val split (hold out last 20% chronologically) ──────────────
    split = int(0.8 * len(X))
    X_tv, y_tv = X[:split], y[:split]  # train+val for CV
    X_te, y_te = X[split:], y[split:]  # final test

    # Normalize entire set before grid search
    X_norm = normalize_signals(X_tv)
    gs_split = int(0.8 * len(X_norm))
    X_gs_tr, y_gs_tr = X_norm[:gs_split], y_tv[:gs_split]
    X_gs_va, y_gs_va = X_norm[gs_split:], y_tv[gs_split:]

    # ── Grid Search ────────────────────────────────────────────────────────
    best_params_map: Dict[str, Dict[str, Any]] = {}
    gs_results: List[Dict[str, Any]] = []
    for mn in args.models:
        logger.info("=== Grid Search: %s ===", mn)
        bp, bv = grid_search(
            mn,
            X_gs_tr,
            y_gs_tr,
            X_gs_va,
            y_gs_va,
            in_channels=in_channels,
            device=device,
            epochs=args.gs_epochs,
        )
        best_params_map[mn] = bp
        gs_results.append({"model": mn, "val_bacc": bv, **bp})

    gs_df = pd.DataFrame(gs_results)
    gs_df.to_csv(OUT_DIR / "grid_search_results.csv", index=False)
    logger.info("Grid search results:\n%s", gs_df.to_string())

    # ── K-Fold CV ──────────────────────────────────────────────────────────
    cv_summary: List[Dict[str, Any]] = []
    best_models: Dict[str, nn.Module] = {}  # best fold-1 model per arch
    last_history: Dict[str, Dict] = {}

    for mn in args.models:
        logger.info("=== K-Fold CV: %s (k=%d) ===", mn, args.k_folds)
        fold_metrics, fold_preds, fold_targets = kfold_cv(
            mn,
            X_tv,
            y_tv,
            best_params=best_params_map[mn],
            in_channels=in_channels,
            device=device,
            k=args.k_folds,
            epochs=args.epochs,
        )

        # Aggregate metrics across folds
        agg: Dict[str, float] = {}
        for key in fold_metrics[0]:
            vals = [fm[key] for fm in fold_metrics]
            agg[f"{key}_mean"] = float(np.mean(vals))
            agg[f"{key}_std"] = float(np.std(vals))
        cv_summary.append({"model": mn, **agg})

        # Confusion matrix on concatenated folds
        all_p = np.concatenate(fold_preds)
        all_t = np.concatenate(fold_targets)
        plot_confusion_matrix(
            all_t,
            all_p,
            title=f"{mn} – CV Confusion Matrix",
            save_path=FIG_DIR / f"{mn}_confusion_matrix.png",
        )
        plot_per_class_metrics(
            all_t,
            all_p,
            title=f"{mn} – Per-Class Metrics",
            save_path=FIG_DIR / f"{mn}_per_class.png",
        )

        # Reload best model (fold 1) for ensemble / SHAP
        ckpt = CKPT_DIR / f"{mn}_fold1.pt"
        if ckpt.exists():
            m = build_model(
                mn, in_channels, dropout=best_params_map[mn].get("dropout", 0.3)
            )
            m.load_state_dict(torch.load(ckpt, map_location=device))
            best_models[mn] = m.to(device).eval()

    cv_df = pd.DataFrame(cv_summary)
    cv_df.to_csv(OUT_DIR / "cv_results.csv", index=False)
    logger.info("CV summary:\n%s", cv_df.to_string())

    # ── Training Curves (re-train once for curves with best params) ────────
    # Use first model as demonstration
    demo_model_name = args.models[0]
    demo_params = best_params_map[demo_model_name]
    X_tr_n = normalize_signals(X_gs_tr)
    X_va_n = normalize_signals(X_gs_va)
    demo_w = compute_class_weights(
        y_gs_tr, method=demo_params.get("weight_method", "sqrt_inverse")
    )
    demo_tl, demo_vl = make_dataloaders(
        X_tr_n, y_gs_tr, X_va_n, y_gs_va, batch_size=demo_params.get("batch_size", 64)
    )
    demo_model = build_model(
        demo_model_name, in_channels, dropout=demo_params.get("dropout", 0.3)
    )
    demo_model, demo_hist = train_model(
        demo_model,
        demo_tl,
        demo_vl,
        device,
        epochs=args.epochs,
        lr=demo_params.get("lr", 1e-3),
        class_weights=demo_w,
        patience=7,
        writer=writer,
        run_tag=demo_model_name,
    )
    plot_training_curves(
        demo_hist,
        title=f"{demo_model_name} Training Curves",
        save_path=FIG_DIR / f"{demo_model_name}_training_curves.png",
    )

    # ── Model Comparison Plot ───────────────────────────────────────────────
    # Build comparison from CV means
    comparison_rows = []
    for row in cv_summary:
        comparison_rows.append(
            {
                "model": row["model"],
                "balanced_accuracy": row.get("balanced_accuracy_mean", 0),
                "precision_macro": row.get("precision_macro_mean", 0),
                "recall_macro": row.get("recall_macro_mean", 0),
                "f1_macro": row.get("f1_macro_mean", 0),
            }
        )
    comp_df = pd.DataFrame(comparison_rows)
    plot_model_comparison(comp_df, FIG_DIR / "model_comparison.png")

    # ── Ensemble ───────────────────────────────────────────────────────────
    logger.info("=== Ensemble Evaluation ===")
    ens_df = run_ensemble(
        model_names=args.models,
        X_val=X_te,
        y_val=y_te,
        best_params_map=best_params_map,
        in_channels=in_channels,
        device=device,
        k_values=(3, args.k_folds),
    )
    if not ens_df.empty:
        ens_df.to_csv(OUT_DIR / "ensemble_results.csv", index=False)
        plot_ensemble_comparison(ens_df, FIG_DIR / "ensemble_comparison.png")
        best_ens = ens_df.loc[ens_df["f1_macro"].idxmax()]
        logger.info("Best ensemble config:\n%s", best_ens.to_string())

        # Final confusion matrix for best ensemble
        best_model_name = args.models[0]
        if best_model_name in best_models:
            val_ds = EEGDataset(normalize_signals(X_te), y_te)
            val_ld = DataLoader(val_ds, batch_size=128, shuffle=False)
            probs_list, w_list = [], []
            for mn, m in best_models.items():
                p, t = get_probabilities(m, val_ld, device)
                probs_list.append(p)
                w_list.append(balanced_accuracy_score(t, p.argmax(1)))
            final_preds = ensemble_vote(
                probs_list, weights=np.array(w_list), method="weighted"
            )
            plot_confusion_matrix(
                t,
                final_preds,
                title="Final Ensemble – Confusion Matrix",
                save_path=FIG_DIR / "ensemble_final_confusion.png",
            )
            plot_per_class_metrics(
                t,
                final_preds,
                title="Final Ensemble – Per-Class Metrics",
                save_path=FIG_DIR / "ensemble_final_per_class.png",
            )
            final_metrics = compute_metrics(t, final_preds)
            logger.info(
                "Final Ensemble Metrics: %s",
                {k: f"{v:.4f}" for k, v in final_metrics.items()},
            )
            with open(OUT_DIR / "final_ensemble_metrics.json", "w") as f:
                json.dump(final_metrics, f, indent=2)

    # ── SHAP ───────────────────────────────────────────────────────────────
    if not args.no_shap and best_models:
        best_mn = max(cv_summary, key=lambda r: r.get("balanced_accuracy_mean", 0))[
            "model"
        ]
        if best_mn in best_models:
            run_shap_analysis(
                model=best_models[best_mn],
                X_bg=X_te,
                X_explain=X_te,
                device=device,
                save_dir=FIG_DIR / "shap",
            )

    # ── Save Full Summary ──────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("FINAL CV SUMMARY")
    logger.info("=" * 60)
    logger.info("\n%s", cv_df.to_string())
    if not ens_df.empty:
        logger.info("\nENSEMBLE RESULTS\n%s", ens_df.to_string())
    logger.info("All outputs saved to: %s", OUT_DIR.resolve())

    writer.close()


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    main()
