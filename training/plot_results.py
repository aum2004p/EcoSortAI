"""
EcoSort AI - Plot Training Results
====================================
สร้างกราฟผลการทดลองทั้งหมดสำหรับสไลด์นำเสนอ
"""
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / 'training' / 'results'
PLOTS_DIR = PROJECT_ROOT / 'training' / 'plots'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams.update({
    'figure.dpi': 150,
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
COLORS = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']

# ---------------------------------------------------------------------------
def load(name):
    p = RESULTS_DIR / f'{name}_results.json'
    with open(p, encoding='utf-8') as f:
        return json.load(f)

# ---------------------------------------------------------------------------
# Plot 1: Training curve (Loss + Accuracy) — Exp 2 Baseline Adam
# ---------------------------------------------------------------------------
def plot_training_curve(data, title, filename):
    epochs = range(1, len(data['history']['train_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=15, fontweight='bold')

    ax1.plot(epochs, data['history']['train_loss'], 'b-o', markersize=3, label='Train Loss')
    ax1.plot(epochs, data['history']['val_loss'],   'r-o', markersize=3, label='Val Loss')
    ax1.set_title('Loss per Epoch')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()

    ax2.plot(epochs, data['history']['train_acc'], 'b-o', markersize=3, label='Train Acc')
    ax2.plot(epochs, data['history']['val_acc'],   'r-o', markersize=3, label='Val Acc')
    ax2.axhline(y=80, color='gray', linestyle='--', alpha=0.7, label='Target 80%')
    ax2.set_title('Accuracy per Epoch')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_ylim(40, 100)
    ax2.legend()

    plt.tight_layout()
    path = str(PLOTS_DIR / filename)
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')

# ---------------------------------------------------------------------------
# Plot 2: Adam vs SGD comparison bar chart — Exp 3
# ---------------------------------------------------------------------------
def plot_optimizer_comparison():
    adam = load('exp3_Adam')
    sgd  = load('exp3_SGD')

    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    adam_vals = [adam['test_accuracy'], adam['test_precision'],
                 adam['test_recall'], adam['test_f1']]
    sgd_vals  = [sgd['test_accuracy'],  sgd['test_precision'],
                 sgd['test_recall'],    sgd['test_f1']]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, adam_vals, width, label='Adam', color='#3498db', alpha=0.85)
    bars2 = ax.bar(x + width/2, sgd_vals,  width, label='SGD',  color='#e74c3c', alpha=0.85)

    ax.set_title('Experiment 3: Adam vs SGD Optimizer Comparison', fontweight='bold')
    ax.set_ylabel('Score (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(70, 100)
    ax.axhline(y=80, color='gray', linestyle='--', alpha=0.7, label='Target 80%')
    ax.legend()

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=10)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    path = str(PLOTS_DIR / 'exp3_optimizer_comparison.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')

# ---------------------------------------------------------------------------
# Plot 3: Learning Rate comparison — Exp 4
# ---------------------------------------------------------------------------
def plot_lr_comparison():
    results = {
        'lr=0.0001': load('exp2_SGD_lr0.0001_bs32'),
        'lr=0.001':  load('exp3_SGD'),
        'lr=0.01':   load('exp2_SGD_lr0.01_bs32'),
    }

    lrs    = list(results.keys())
    accs   = [r['test_accuracy']  for r in results.values()]
    precs  = [r['test_precision'] for r in results.values()]
    recs   = [r['test_recall']    for r in results.values()]
    f1s    = [r['test_f1']        for r in results.values()]

    x = np.arange(len(lrs))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - 1.5*width, accs,  width, label='Accuracy',  color='#3498db', alpha=0.85)
    ax.bar(x - 0.5*width, precs, width, label='Precision', color='#2ecc71', alpha=0.85)
    ax.bar(x + 0.5*width, recs,  width, label='Recall',    color='#e74c3c', alpha=0.85)
    ax.bar(x + 1.5*width, f1s,   width, label='F1-Score',  color='#f39c12', alpha=0.85)

    ax.set_title('Experiment 4: Learning Rate Comparison (SGD)', fontweight='bold')
    ax.set_ylabel('Score (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(lrs)
    ax.set_xlabel('Learning Rate')
    ax.set_ylim(50, 100)
    ax.axhline(y=80, color='gray', linestyle='--', alpha=0.7, label='Target 80%')
    ax.legend()

    for i, acc in enumerate(accs):
        ax.text(x[i] - 1.5*width, acc + 0.5, f'{acc:.1f}%',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    path = str(PLOTS_DIR / 'exp4_lr_comparison.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')

# ---------------------------------------------------------------------------
# Plot 4: Confusion Matrix — Best model (SGD lr=0.001)
# ---------------------------------------------------------------------------
def plot_confusion_matrix(data, title, filename):
    cm = np.array(data['confusion_matrix'])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues')
    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.08)
    cbar.set_label('(%)', fontsize=11)

    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha='right')
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(title, fontweight='bold')

    thresh = cm_norm.max() / 2
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f'{cm[i,j]}\n({cm_norm[i,j]:.0f}%)',
                    ha='center', va='center', fontsize=9,
                    color='white' if cm_norm[i,j] > thresh else 'black')

    plt.tight_layout()
    path = str(PLOTS_DIR / filename)
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')

# ---------------------------------------------------------------------------
# Plot 5: All experiments summary bar chart
# ---------------------------------------------------------------------------
def plot_summary():
    experiments = [
        ('Exp2\nAdam lr=0.001', load('exp2_Adam_lr0.001_bs32')['test_accuracy']),
        ('Exp3\nAdam lr=0.001', load('exp3_Adam')['test_accuracy']),
        ('Exp3\nSGD lr=0.001',  load('exp3_SGD')['test_accuracy']),
        ('Exp4\nSGD lr=0.0001', load('exp2_SGD_lr0.0001_bs32')['test_accuracy']),
        ('Exp4\nSGD lr=0.01',   load('exp2_SGD_lr0.01_bs32')['test_accuracy']),
    ]

    names = [e[0] for e in experiments]
    accs  = [e[1] for e in experiments]
    colors = ['#3498db','#3498db','#e74c3c','#95a5a6','#e67e22']

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(names, accs, color=colors, alpha=0.85, edgecolor='white', linewidth=1.2)

    ax.axhline(y=80, color='red', linestyle='--', linewidth=1.5, label='Target 80%', alpha=0.7)
    ax.set_title('All Experiments — Test Accuracy Summary', fontweight='bold')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_ylim(60, 100)
    ax.legend()

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    legend_patches = [
        mpatches.Patch(color='#3498db', label='Adam'),
        mpatches.Patch(color='#e74c3c', label='SGD (Best)'),
        mpatches.Patch(color='#95a5a6', label='SGD lr too low'),
        mpatches.Patch(color='#e67e22', label='SGD lr=0.01'),
    ]
    ax.legend(handles=legend_patches + [plt.Line2D([0],[0],color='red',linestyle='--',label='Target 80%')],
              loc='lower right')

    plt.tight_layout()
    path = str(PLOTS_DIR / 'summary_all_experiments.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')

# ---------------------------------------------------------------------------
# Plot 6: SGD vs Adam training curves side by side
# ---------------------------------------------------------------------------
def plot_adam_vs_sgd_curves():
    adam = load('exp3_Adam')
    sgd  = load('exp3_SGD')

    epochs_a = range(1, len(adam['history']['val_acc']) + 1)
    epochs_s = range(1, len(sgd['history']['val_acc']) + 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs_a, adam['history']['val_acc'], 'b-o', markersize=3, label=f"Adam (best val {adam['best_val_acc']:.1f}%)")
    ax.plot(epochs_s, sgd['history']['val_acc'],  'r-o', markersize=3, label=f"SGD  (best val {sgd['best_val_acc']:.1f}%)")
    ax.axhline(y=80, color='gray', linestyle='--', alpha=0.7, label='Target 80%')
    ax.set_title('Experiment 3: Validation Accuracy — Adam vs SGD', fontweight='bold')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation Accuracy (%)')
    ax.set_ylim(40, 100)
    ax.legend()

    plt.tight_layout()
    path = str(PLOTS_DIR / 'exp3_val_acc_curves.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')

# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("Generating plots...")

    exp2 = load('exp2_Adam_lr0.001_bs32')
    plot_training_curve(exp2,
        'Experiment 2: Baseline CNN (ResNet18, Adam, lr=0.001)',
        'exp2_training_curve.png')

    plot_optimizer_comparison()
    plot_adam_vs_sgd_curves()
    plot_lr_comparison()

    best = load('exp3_SGD')
    plot_confusion_matrix(best,
        'Confusion Matrix — Best Model (SGD lr=0.001, Acc=88.76%)',
        'confusion_matrix_best.png')

    plot_summary()

    print(f"\nAll plots saved to: {PLOTS_DIR}")
    print("\nFiles:")
    for f in sorted(PLOTS_DIR.iterdir()):
        print(f"  {f.name}")
