"""
EcoSort AI - Waste Category Classifier Training
=================================================
Trains a ResNet18 CNN to classify waste into 6 categories:
  cardboard, glass, metal, paper, plastic, trash

Experiments:
  - Exp 2: Baseline CNN training
  - Exp 3: Compare Adam vs SGD optimizer
  - Exp 4: Tune learning rate and batch size
  - Exp 5: Dropout and Early Stopping

Usage:
  python training/train_waste_classifier.py --source <path_to_trashnet>
  python training/train_waste_classifier.py --source <path> --optimizer SGD
  python training/train_waste_classifier.py --source <path> --compare-optimizers
"""

import os
import sys
import json
import shutil
import random
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
RESULTS_DIR = PROJECT_ROOT / 'training' / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------
def prepare_split(source_dir, output_dir, train_ratio=0.7, val_ratio=0.2, seed=42):
    """Split TrashNet into train/val/test for 6-class classification."""
    random.seed(seed)
    output_dir = Path(output_dir)

    for split in ['train', 'val', 'test']:
        for cls in CLASSES:
            (output_dir / split / cls).mkdir(parents=True, exist_ok=True)

    source = Path(source_dir)
    total = 0
    split_counts = {s: {c: 0 for c in CLASSES} for s in ['train', 'val', 'test']}

    for cls in CLASSES:
        cls_dir = source / cls
        images = sorted([f for f in cls_dir.iterdir()
                         if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
        random.shuffle(images)
        n = len(images)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        splits = {
            'train': images[:n_train],
            'val':   images[n_train:n_train + n_val],
            'test':  images[n_train + n_val:],
        }
        for split_name, split_imgs in splits.items():
            for img in split_imgs:
                dest = output_dir / split_name / cls / img.name
                if not dest.exists():
                    shutil.copy2(img, dest)
            split_counts[split_name][cls] = len(split_imgs)
            total += len(split_imgs)

    print(f"\nDataset split ({total} images):")
    for split_name, counts in split_counts.items():
        print(f"  {split_name:5s}: {sum(counts.values())} | " +
              " | ".join(f"{c}: {v}" for c, v in counts.items()))

    return str(output_dir)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(data_dir, epochs=30, batch_size=32, optimizer_name='Adam',
          lr=0.001, patience=10, dropout=0.5, name='exp'):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import transforms, models
    from torchvision.datasets import ImageFolder
    # Compute metrics manually (no sklearn dependency)
    def calc_metrics(y_true, y_pred, n_classes):
        cm = [[0]*n_classes for _ in range(n_classes)]
        for t, p in zip(y_true, y_pred):
            cm[t][p] += 1
        acc = sum(cm[i][i] for i in range(n_classes)) / len(y_true) * 100
        prec_list, rec_list, f1_list = [], [], []
        for i in range(n_classes):
            tp = cm[i][i]
            fp = sum(cm[j][i] for j in range(n_classes)) - tp
            fn = sum(cm[i][j] for j in range(n_classes)) - tp
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f = 2*p*r/(p+r) if (p+r) > 0 else 0.0
            prec_list.append(p); rec_list.append(r); f1_list.append(f)
        return acc, np.mean(prec_list)*100, np.mean(rec_list)*100, np.mean(f1_list)*100, cm

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"Experiment: {name}")
    print(f"  Device:    {device}")
    print(f"  Optimizer: {optimizer_name}  LR: {lr}  Batch: {batch_size}")
    print(f"  Epochs:    {epochs}  Patience: {patience}  Dropout: {dropout}")
    print(f"{'='*60}")

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2,
                               saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    train_ds = ImageFolder(os.path.join(data_dir, 'train'), transform=train_tf)
    val_ds   = ImageFolder(os.path.join(data_dir, 'val'),   transform=eval_tf)
    test_ds  = ImageFolder(os.path.join(data_dir, 'test'),  transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2)

    # ResNet18 with transfer learning
    # Load weights from local cache if available, else use pretrained=False
    weights_cache = Path.home() / '.cache' / 'torch' / 'hub' / 'checkpoints' / 'resnet18-f37072fd.pth'
    model = models.resnet18(weights=None)
    if weights_cache.exists():
        state = torch.load(str(weights_cache), map_location='cpu')
        model.load_state_dict(state)
        print(f"  Loaded ResNet18 weights from local cache")
    else:
        print(f"  Warning: No pretrained weights found, training from scratch")
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(512, len(CLASSES))
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    if optimizer_name == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_acc = 0.0
    best_epoch = 0
    no_improve = 0
    best_weights_path = str(RESULTS_DIR / f'{name}_best.pth')

    for epoch in range(1, epochs + 1):
        # --- Train ---
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += imgs.size(0)

        # --- Validate ---
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += imgs.size(0)

        t_loss = train_loss / train_total
        v_loss = val_loss / val_total
        t_acc  = train_correct / train_total * 100
        v_acc  = val_correct / val_total * 100

        history['train_loss'].append(round(t_loss, 4))
        history['val_loss'].append(round(v_loss, 4))
        history['train_acc'].append(round(t_acc, 2))
        history['val_acc'].append(round(v_acc, 2))

        print(f"Epoch [{epoch:3d}/{epochs}] "
              f"Train Loss: {t_loss:.4f} Acc: {t_acc:.1f}% | "
              f"Val Loss: {v_loss:.4f} Acc: {v_acc:.1f}%")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), best_weights_path)
        else:
            no_improve += 1

        if no_improve >= patience:
            print(f"  Early stopping at epoch {epoch} (best val acc: {best_val_acc:.1f}% at epoch {best_epoch})")
            break

        scheduler.step()

    # --- Test evaluation ---
    print(f"\nLoading best weights (epoch {best_epoch}, val_acc={best_val_acc:.1f}%)...")
    model.load_state_dict(torch.load(best_weights_path, map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    acc, prec, rec, f1, cm = calc_metrics(all_labels, all_preds, len(CLASSES))

    print(f"\n{'='*60}")
    print(f"Test Results for {name}:")
    print(f"  Accuracy:  {acc:.2f}%")
    print(f"  Precision: {prec:.2f}%")
    print(f"  Recall:    {rec:.2f}%")
    print(f"  F1-Score:  {f1:.2f}%")
    print(f"{'='*60}\n")

    result = {
        'name': name,
        'optimizer': optimizer_name,
        'lr': lr,
        'batch_size': batch_size,
        'dropout': dropout,
        'best_epoch': best_epoch,
        'best_val_acc': round(best_val_acc, 2),
        'test_accuracy': round(acc, 2),
        'test_precision': round(prec, 2),
        'test_recall': round(rec, 2),
        'test_f1': round(f1, 2),
        'confusion_matrix': cm,
        'classes': CLASSES,
        'history': history,
    }

    result_path = str(RESULTS_DIR / f'{name}_results.json')
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Results saved: {result_path}")

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True,
                        help='Path to TrashNet dataset-resized folder')
    parser.add_argument('--optimizer', default='Adam', choices=['Adam', 'SGD'])
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--compare-optimizers', action='store_true')
    args = parser.parse_args()

    data_dir = str(PROJECT_ROOT / 'data' / 'waste_cnn_dataset')
    print("Preparing dataset split...")
    prepare_split(args.source, data_dir)

    if args.compare_optimizers:
        # Exp 3: Compare Adam vs SGD
        results = []
        for opt in ['Adam', 'SGD']:
            r = train(data_dir, epochs=args.epochs, batch_size=args.batch,
                      optimizer_name=opt, lr=args.lr,
                      patience=args.patience, dropout=args.dropout,
                      name=f'exp3_{opt}')
            results.append(r)

        compare_path = str(RESULTS_DIR / 'exp3_optimizer_comparison.json')
        with open(compare_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nComparison saved: {compare_path}")
        print(f"\nAdam  Accuracy: {results[0]['test_accuracy']:.2f}%")
        print(f"SGD   Accuracy: {results[1]['test_accuracy']:.2f}%")
    else:
        train(data_dir, epochs=args.epochs, batch_size=args.batch,
              optimizer_name=args.optimizer, lr=args.lr,
              patience=args.patience, dropout=args.dropout,
              name=f'exp2_{args.optimizer}_lr{args.lr}_bs{args.batch}')
