#!/usr/bin/env python3
"""Train a compact Depthwise-Separable CNN for underwater defect detection and export to ONNX.

Designed to run seamlessly on Kaggle GPU (auto-detects /kaggle/input/auv-gazebo-defect-dataset)
or locally via CLI arguments. Exports a self-contained ONNX model verified against both
PyTorch and OpenCV cv2.dnn.readNetFromONNX().

Classes (locked index order):
  0: crack
  1: corrosion
  2: biofouling
  3: none
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import random
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


CLASSES = ('crack', 'corrosion', 'biofouling', 'none')
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}
INPUT_SIZE = 128
ROI_MARGIN_X = 0.22
ROI_MARGIN_Y = 0.05


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preprocess_roi_rgb(
    bgr_image: np.ndarray,
    input_size: int = INPUT_SIZE,
    roi_margin_x: float = ROI_MARGIN_X,
    roi_margin_y: float = ROI_MARGIN_Y,
) -> np.ndarray:
    """Crop inspection ROI and resize to RGB uint8 (H, W, 3) matching ROS 2 runtime."""
    h, w = bgr_image.shape[:2]
    x0, x1 = int(w * roi_margin_x), int(w * (1.0 - roi_margin_x))
    y0, y1 = int(h * roi_margin_y), int(h * (1.0 - roi_margin_y))
    roi = bgr_image[y0:y1, x0:x1]
    resized = cv2.resize(roi, (input_size, input_size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def augment_underwater_rgb(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply underwater turbidity, lighting, noise, and geometric augmentations."""
    img = rgb.copy()
    h, w = img.shape[:2]

    # Horizontal flip
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)

    # Slight rotation + scale + translation
    if rng.random() < 0.75:
        angle = float(rng.uniform(-12.0, 12.0))
        scale = float(rng.uniform(0.90, 1.12))
        tx = float(rng.uniform(-0.08, 0.08)) * w
        ty = float(rng.uniform(-0.08, 0.08)) * h
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        img = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    # Underwater brightness / contrast / teal turbidity haze
    if rng.random() < 0.8:
        alpha = float(rng.uniform(0.75, 1.25))
        beta = float(rng.uniform(-18.0, 18.0))
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if rng.random() < 0.4:
        # Subtle teal water turbidity veil
        haze_strength = float(rng.uniform(0.03, 0.16))
        teal = np.array([25.0, 75.0, 88.0], dtype=np.float32)
        img = np.clip(
            img.astype(np.float32) * (1.0 - haze_strength) + teal * haze_strength,
            0,
            255,
        ).astype(np.uint8)

    # Sensor noise or slight motion blur
    if rng.random() < 0.35:
        sigma = float(rng.uniform(2.0, 7.0))
        noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (3, 3), 0)

    return img


class UnderwaterDefectDataset(Dataset):
    """Dataset of pre-loaded ROI-cropped RGB frames for fast GPU/CPU training."""

    def __init__(
        self,
        images_rgb: List[np.ndarray],
        labels: List[int],
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.images_rgb = images_rgb
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.images_rgb[idx]
        if self.augment:
            img = augment_underwater_rgb(img, self.rng)
        tensor = torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32) / 255.0)
        return tensor, self.labels[idx]


class DepthwiseSeparableBlock(nn.Module):
    """MobileNet-style depthwise separable conv block using OpenCV-safe ops only."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UnderwaterDefectCNN(nn.Module):
    """Compact ~55k-parameter CNN optimized for CPU-only ROS 2 inference via OpenCV DNN."""

    def __init__(self, num_classes: int = len(CLASSES)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            DepthwiseSeparableBlock(24, 48, stride=2),   # 64 -> 32
            DepthwiseSeparableBlock(48, 96, stride=2),   # 32 -> 16
            DepthwiseSeparableBlock(96, 128, stride=2),  # 16 -> 8
            DepthwiseSeparableBlock(128, 160, stride=2), # 8 -> 4
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=0.25)
        self.classifier = nn.Linear(160, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, object]:
    """Compute accuracy, macro-F1, per-class precision/recall/F1, and confusion matrix."""
    n = len(CLASSES)
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    f1_list = []
    for i, name in enumerate(CLASSES):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)
        per_class[name] = {
            'precision': round(prec, 4),
            'recall': round(rec, 4),
            'f1': round(f1, 4),
            'support': int(cm[i, :].sum()),
        }
        f1_list.append(f1)

    acc = float(np.trace(cm)) / max(float(cm.sum()), 1.0)
    return {
        'accuracy': round(acc, 4),
        'macro_f1': round(float(np.mean(f1_list)), 4),
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
    }


def stratified_split_indices(
    labels: List[int],
    val_ratio: float,
    seed: int,
) -> Tuple[List[int], List[int]]:
    rng = np.random.default_rng(seed)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for cls_idx in range(len(CLASSES)):
        cls_indices = [i for i, y in enumerate(labels) if y == cls_idx]
        rng.shuffle(cls_indices)
        n_val = max(1, int(round(len(cls_indices) * val_ratio)))
        val_idx.extend(cls_indices[:n_val])
        train_idx.extend(cls_indices[n_val:])
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def export_and_verify_onnx(
    model: nn.Module,
    onnx_path: Path,
    sample_batch: np.ndarray,
) -> float:
    """Export PyTorch model to ONNX and verify parity with OpenCV cv2.dnn."""
    model_cpu = model.to('cpu').eval()
    dummy = torch.from_numpy(sample_batch[:1].astype(np.float32))

    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['logits'],
        dynamic_axes={'input': {0: 'batch_size'}, 'logits': {0: 'batch_size'}},
    )
    try:
        torch.onnx.export(model_cpu, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, str(onnx_path), **export_kwargs)

    # Verify with OpenCV DNN (exact runtime backend used in ROS 2 defect_detector_node)
    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    max_delta = 0.0
    with torch.no_grad():
        for i in range(len(sample_batch)):
            x = sample_batch[i : i + 1].astype(np.float32)
            torch_logits = model_cpu(torch.from_numpy(x)).numpy()
            net.setInput(x)
            cv_logits = net.forward()
            delta = float(np.max(np.abs(torch_logits - cv_logits)))
            max_delta = max(max_delta, delta)

    if max_delta >= 1e-3:
        raise RuntimeError(f'ONNX parity check failed: max_abs_diff={max_delta:.6f}')
    return max_delta


def evaluate_holdout_a2(onnx_path: Path, holdout_dir: Path) -> Dict[str, Dict[str, object]]:
    """Evaluate exported ONNX model on Anggota 2's real Gazebo captures + clean negative crops."""
    if not holdout_dir.exists():
        return {}

    net = cv2.dnn.readNetFromONNX(str(onnx_path))

    def predict_bgr(bgr: np.ndarray) -> Tuple[str, float, List[float]]:
        rgb = preprocess_roi_rgb(bgr)
        blob = rgb.transpose(2, 0, 1).astype(np.float32)[np.newaxis, ...] / 255.0
        net.setInput(blob)
        logits = net.forward().reshape(-1)
        shifted = logits - np.max(logits)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        idx = int(np.argmax(probs))
        return CLASSES[idx], float(probs[idx]), [round(float(p), 4) for p in probs]

    results: Dict[str, Dict[str, object]] = {}
    cases = [
        ('camera_sdnet_pier.png', 'crack'),
        ('camera_pier_defects.png', 'biofouling'),
        ('camera_steel_corrosion.png', 'corrosion'),
    ]
    for fname, expected in cases:
        fpath = holdout_dir / fname
        if fpath.exists():
            bgr = cv2.imread(str(fpath))
            pred, conf, probs = predict_bgr(bgr)
            results[fname] = {
                'expected': expected,
                'predicted': pred,
                'confidence': round(conf, 4),
                'probs': dict(zip(CLASSES, probs)),
                'correct': pred == expected,
            }

    pier_path = holdout_dir / 'camera_pier_defects.png'
    steel_path = holdout_dir / 'camera_steel_corrosion.png'
    if pier_path.exists():
        pier_bgr = cv2.imread(str(pier_path))
        clean_concrete = cv2.resize(pier_bgr[120:210, 340:415], (640, 480))
        pred, conf, probs = predict_bgr(clean_concrete)
        results['crop_clean_concrete'] = {
            'expected': 'none',
            'predicted': pred,
            'confidence': round(conf, 4),
            'probs': dict(zip(CLASSES, probs)),
            'correct': pred == 'none',
        }
    if steel_path.exists():
        steel_bgr = cv2.imread(str(steel_path))
        water_seabed = cv2.resize(steel_bgr[:, :250], (640, 480))
        pred, conf, probs = predict_bgr(water_seabed)
        results['crop_water_seabed'] = {
            'expected': 'none',
            'predicted': pred,
            'confidence': round(conf, 4),
            'probs': dict(zip(CLASSES, probs)),
            'correct': pred == 'none',
        }
    return results


def resolve_default_paths() -> Tuple[Path, Path]:
    kaggle_input = Path('/kaggle/input')
    if kaggle_input.exists():
        matches = list(kaggle_input.rglob('manifest.csv'))
        if matches:
            return matches[0].parent, Path('/kaggle/working')
    local_ds = Path(__file__).resolve().parents[1] / 'dataset'
    local_out = Path(__file__).resolve().parents[1] / 'models'
    return local_ds, local_out


def main() -> None:
    default_ds, default_out = resolve_default_paths()
    parser = argparse.ArgumentParser(description='Train lightweight CNN for AUV defect detection')
    parser.add_argument('--dataset-dir', type=Path, default=default_ds)
    parser.add_argument('--output-dir', type=Path, default=default_out)
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--val-ratio', type=float, default=0.20)
    parser.add_argument('--seed', type=int, default=42)
    args, _ = parser.parse_known_args()

    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[Setup] device={device}, dataset={args.dataset_dir}, output={args.output_dir}', flush=True)

    manifest_path = args.dataset_dir / 'manifest.csv'
    if not manifest_path.exists():
        raise FileNotFoundError(f'manifest.csv not found in {args.dataset_dir}')

    images_rgb: List[np.ndarray] = []
    labels: List[int] = []
    with manifest_path.open('r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            img_path = args.dataset_dir / row['image_path']
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            images_rgb.append(preprocess_roi_rgb(bgr))
            labels.append(CLASS_TO_IDX[row['label']])

    print(f'[Data] loaded {len(labels)} frames across {len(CLASSES)} classes', flush=True)
    train_idx, val_idx = stratified_split_indices(labels, args.val_ratio, args.seed)

    train_ds = UnderwaterDefectDataset(
        [images_rgb[i] for i in train_idx],
        [labels[i] for i in train_idx],
        augment=True,
        seed=args.seed,
    )
    val_ds = UnderwaterDefectDataset(
        [images_rgb[i] for i in val_idx],
        [labels[i] for i in val_idx],
        augment=False,
        seed=args.seed + 1,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = UnderwaterDefectCNN(num_classes=len(CLASSES)).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f'[Model] UnderwaterDefectCNN parameters={param_count:,}', flush=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_f1 = -1.0
    best_state = None
    best_val_metrics: Dict[str, object] = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_loss += float(loss.item()) * xb.size(0)
        scheduler.step()
        train_loss /= max(len(train_ds), 1)

        model.eval()
        y_true: List[int] = []
        y_pred: List[int] = []
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                val_loss += float(criterion(logits, yb).item()) * xb.size(0)
                preds = torch.argmax(logits, dim=1)
                y_true.extend(yb.cpu().tolist())
                y_pred.extend(preds.cpu().tolist())
        val_loss /= max(len(val_ds), 1)
        metrics = compute_metrics(y_true, y_pred)

        if float(metrics['macro_f1']) >= best_f1:
            best_f1 = float(metrics['macro_f1'])
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = metrics

        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(
                f'[Epoch {epoch:02d}/{args.epochs}] '
                f'train_loss={train_loss:.4f} val_loss={val_loss:.4f} '
                f'val_acc={metrics["accuracy"]:.4f} val_f1={metrics["macro_f1"]:.4f}',
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output_dir / 'defect_cnn.onnx'
    sample_batch = np.stack([
        images_rgb[i].transpose(2, 0, 1).astype(np.float32) / 255.0
        for i in val_idx[:8]
    ])
    max_delta = export_and_verify_onnx(model, onnx_path, sample_batch)
    onnx_size_kb = round(os.path.getsize(onnx_path) / 1024.0, 2)
    print(f'[ONNX] exported {onnx_path} ({onnx_size_kb} KB), cv2_max_delta={max_delta:.2e}', flush=True)

    holdout_results = evaluate_holdout_a2(onnx_path, args.dataset_dir / 'holdout_a2')
    print(f'[Holdout A2] {json.dumps(holdout_results, indent=2)}', flush=True)

    report = {
        'model_name': 'UnderwaterDefectCNN',
        'classes': list(CLASSES),
        'input_size': INPUT_SIZE,
        'roi_margin_x': ROI_MARGIN_X,
        'roi_margin_y': ROI_MARGIN_Y,
        'param_count': param_count,
        'onnx_size_kb': onnx_size_kb,
        'onnx_cv2_max_abs_diff': max_delta,
        'train_samples': len(train_ds),
        'val_samples': len(val_ds),
        'epochs': args.epochs,
        'seed': args.seed,
        'device': str(device),
        'validation_metrics': best_val_metrics,
        'holdout_a2_evaluation': holdout_results,
    }
    metrics_path = args.output_dir / 'training_metrics.json'
    metrics_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'[Done] saved metrics to {metrics_path}', flush=True)


if __name__ == '__main__':
    main()
