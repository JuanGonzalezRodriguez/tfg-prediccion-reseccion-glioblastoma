"""Motor de entrenamiento y evaluación unificado."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, average_precision_score, f1_score,
)


def _unpack(batch, device):
    """Desempaqueta un lote de 3 elementos (imagen, centroide, etiqueta) o de 4"""
    images, coords, y = batch[0], batch[1], batch[2]
    mask = batch[3] if len(batch) > 3 else None
    images = images.to(device); coords = coords.to(device)
    if mask is not None:
        mask = mask.to(device)
    return images, coords, y.to(device).float().view(-1), mask


def _forward(model, images, coords, uses_coords: bool, mask=None):
    kw = {} if mask is None else {"mask": mask}
    if uses_coords:
        return model(images, coords, **kw).view(-1)
    return model(images, **kw).view(-1)


@torch.no_grad()
def _collect(model, loader, criterion, device, uses_coords):
    """Pasa un loader en eval y devuelve (loss_media, probs, labels)."""
    model.eval()
    tot_loss, n = 0.0, 0
    probs, labels = [], []
    for batch in loader:
        images, coords, y, mask = _unpack(batch, device)
        out = _forward(model, images, coords, uses_coords, mask)
        tot_loss += criterion(out, y).item() * images.size(0); n += images.size(0)
        probs.extend(torch.sigmoid(out).cpu().numpy().tolist())
        labels.extend(y.cpu().numpy().tolist())
    return tot_loss / max(n, 1), np.array(probs), np.array(labels)


def cosine_warmstart(optimizer, t_max: int, warmstart: int):
    """LR por época = el CosineAnnealingLR_Warmstart del FM (framework/base_model.py)."""
    import math
    W, T = int(warmstart), int(t_max) - int(warmstart)
    if T <= 0:
        raise ValueError(f"T_max={t_max} debe superar warmstart={warmstart}")

    def factor(e):
        if e < W:
            return (e + 1) / (W + 1)
        return (1 + math.cos(math.pi * (e - W) / T)) / 2
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _safe_auc(y, p):
    try:
        if len(set(y.tolist())) < 2: return float("nan")
        return float(roc_auc_score(y, p))
    except Exception:
        return float("nan")


def train_model(
    model, train_loader, val_loader, criterion, optimizer, device, uses_coords: bool,
    num_epochs: int = 10, patience: int = 12, ckpt_path: str | Path | None = None,
    select_by: str = "val_auc", logger=None, al_final_epoca=None, scheduler=None,
) -> dict:
    """Entrena y se queda con los mejores pesos según Val/AUROC (mode=max)."""
    def _log(m): (logger.info if logger else print)(m)

    train_losses, val_losses, train_accs, val_accs, val_aucs = [], [], [], [], []
    mejor_pesos = copy.deepcopy(model.state_dict())
    mejor_score = -float("inf")
    epochs_no_improve = 0
    if ckpt_path is not None:
        ckpt_path = Path(ckpt_path); ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    _log(f"Entrenando ({num_epochs} épocas, patience={patience}, select_by={select_by})...")
    import time
    for epoch in range(num_epochs):
        t0 = time.perf_counter()
        model.train(); running, correct, total = 0.0, 0, 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False):
            images, coords, labels, mask = _unpack(batch, device)
            optimizer.zero_grad()
            out = _forward(model, images, coords, uses_coords, mask)
            loss = criterion(out, labels); loss.backward(); optimizer.step()
            running += loss.item() * images.size(0)
            correct += ((torch.sigmoid(out) > 0.5).float() == labels).sum().item()
            total += labels.size(0)
        tr_loss = running / len(train_loader.dataset); tr_acc = correct / max(total, 1)

        v_loss, v_probs, v_labels = _collect(model, val_loader, criterion, device, uses_coords)
        v_acc = accuracy_score(v_labels, (v_probs > 0.5).astype(int)) if len(v_labels) else float("nan")
        v_auc = _safe_auc(v_labels, v_probs)
        train_losses.append(tr_loss); val_losses.append(v_loss)
        train_accs.append(tr_acc); val_accs.append(v_acc); val_aucs.append(v_auc)

        score = (v_auc if (select_by == "val_auc" and not np.isnan(v_auc)) else -v_loss)
        _log(f"Epoch [{epoch+1}/{num_epochs}] Train L={tr_loss:.4f} A={tr_acc:.3f} | "
             f"Val L={v_loss:.4f} A={v_acc:.3f} AUROC={v_auc:.3f} | "
             f"lr={optimizer.param_groups[0]['lr']:.3e} t={time.perf_counter() - t0:.1f}s")

        if scheduler is not None:
            scheduler.step()
        if score > mejor_score:
            mejor_score = score; mejor_pesos = copy.deepcopy(model.state_dict()); epochs_no_improve = 0
            if ckpt_path is not None: torch.save(mejor_pesos, ckpt_path)
        else:
            epochs_no_improve += 1
            if patience > 0 and epochs_no_improve >= patience:
                if al_final_epoca is not None:
                    al_final_epoca(epoch, v_auc)
                _log(f"Early stopping: sin mejora en {patience} épocas."); break
        if al_final_epoca is not None:
            al_final_epoca(epoch, v_auc)

    model.load_state_dict(mejor_pesos)
    return {"train_losses": train_losses, "val_losses": val_losses,
            "train_accs": train_accs, "val_accs": val_accs, "val_aucs": val_aucs,
            "best_val_score": mejor_score, "select_by": select_by}


@torch.no_grad()
def evaluate(model, loader, device, uses_coords: bool, criterion=None,
             desc: str = "Evaluando", logger=None) -> dict:
    """Evalúa un loader. Devuelve probs, preds duras, labels y métricas completas"""
    def _log(m): (logger.info if logger else print)(m)
    if criterion is None:
        criterion = torch.nn.BCEWithLogitsLoss()
    _, probs, labels = _collect(model, loader, criterion, device, uses_coords)
    preds = (probs > 0.5).astype(int)
    y = labels.astype(int)

    maj = int(round(y.mean())) if len(y) else 0   # clase mayoritaria
    metrics = dict(
        auroc=_safe_auc(labels, probs),
        pr_auc=float(average_precision_score(y, probs)) if len(set(y.tolist())) > 1 else float("nan"),
        f1=float(f1_score(y, preds, zero_division=0)),
        balanced_acc=float(balanced_accuracy_score(y, preds)) if len(set(y.tolist())) > 1 else float("nan"),
        accuracy=float(accuracy_score(y, preds)),
        majority_baseline_acc=float((y == maj).mean()) if len(y) else float("nan"),
        n=int(len(y)), n_pos=int(y.sum()), n_neg=int((1 - y).sum()),
    )
    cm = confusion_matrix(y, preds).tolist()
    _log(f"{desc}: AUROC={metrics['auroc']:.3f} PR-AUC={metrics['pr_auc']:.3f} "
         f"acc={metrics['accuracy']:.3f} (baseline {metrics['majority_baseline_acc']:.3f}) "
         f"bal_acc={metrics['balanced_acc']:.3f} F1={metrics['f1']:.3f}")
    return {"probs": probs.tolist(), "predictions": preds.tolist(), "labels": y.tolist(),
            "conf_matrix": cm, "metrics": metrics,
            "test_acc": metrics["accuracy"],   # retrocompat con train.py
            "class_report": classification_report(y, preds, output_dict=True, zero_division=0)}
