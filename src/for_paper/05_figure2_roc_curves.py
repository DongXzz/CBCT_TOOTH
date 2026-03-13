"""
Figure 2 — ROC curves using saved predictions from test_predictions_per_image.csv.
Left panel:  per-modality macro-average ROC (one-vs-rest)
Right panel: per-severity-class ROC (all modalities combined)
Saves to claude_outputs/figure2_roc_curves.png.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

OUT = 'results/for_paper'

df      = pd.read_csv(f'{OUT}/test_predictions_per_image.csv')
classes = [0, 1, 2]
names   = ['Normal', 'Mild', 'Severe']

VIEW_LABEL = {
    'pano':    'Panoramic',
    'cross':   'Cross-sectional',
    'lateral': 'Lateral Ceph',
    'frontal': 'Frontal Ceph',
}
colors     = ['#1565C0', '#2E7D32', '#F57F17', '#C62828']
linestyles = ['-', '-', '--', '--']

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ── Left: per-modality macro-average ROC ──────────────────────────
ax = axes[0]
modality_results = {}

for (view, mod_name), color, ls in zip(VIEW_LABEL.items(), colors, linestyles):
    subset = df[df['view'] == view]
    y_true = subset['score'].values
    y_prob = subset[['prob_0', 'prob_1', 'prob_2']].values
    y_bin  = label_binarize(y_true, classes=classes)

    fprs, tprs, roc_aucs = {}, {}, {}
    for i in range(3):
        fprs[i], tprs[i], _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_aucs[i] = auc(fprs[i], tprs[i])
    macro_auc = np.mean(list(roc_aucs.values()))

    modality_results[mod_name] = {'per_class': roc_aucs, 'macro': macro_auc}

    all_fpr  = np.unique(np.concatenate([fprs[i] for i in range(3)]))
    mean_tpr = np.mean([np.interp(all_fpr, fprs[i], tprs[i]) for i in range(3)], axis=0)

    ax.plot(all_fpr, mean_tpr, color=color, lw=2.2, linestyle=ls,
            label=f'{mod_name}  (AUC = {macro_auc:.2f})')

ax.plot([0, 1], [0, 1], 'k--', lw=1.2, alpha=0.5, label='Random classifier')
ax.set_xlabel('1 − Specificity (False Positive Rate)', fontsize=12)
ax.set_ylabel('Sensitivity (True Positive Rate)', fontsize=12)
ax.set_title('ROC by Imaging Modality\n(Macro-average, One-vs-Rest)', fontsize=12, fontweight='bold')
ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
ax.grid(True, linestyle=':', alpha=0.5)

# ── Right: per-class ROC (all modalities combined) ────────────────
ax = axes[1]
y_true_all = df['score'].values
y_prob_all = df[['prob_0', 'prob_1', 'prob_2']].values
y_bin_all  = label_binarize(y_true_all, classes=classes)

class_colors = ['#1A237E', '#1B5E20', '#B71C1C']
class_ls     = ['-', '--', '-.']
for i, (cname, cc, cls) in enumerate(zip(names, class_colors, class_ls)):
    fpr, tpr, _ = roc_curve(y_bin_all[:, i], y_prob_all[:, i])
    a = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=cc, lw=2.2, linestyle=cls, label=f'{cname}  (AUC = {a:.2f})')

ax.plot([0, 1], [0, 1], 'k--', lw=1.2, alpha=0.5, label='Random classifier')
ax.set_xlabel('1 − Specificity (False Positive Rate)', fontsize=12)
ax.set_ylabel('Sensitivity (True Positive Rate)', fontsize=12)
ax.set_title('ROC by Severity Class\n(All modalities combined, One-vs-Rest)', fontsize=12, fontweight='bold')
ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
ax.grid(True, linestyle=':', alpha=0.5)

plt.suptitle('Figure 2 — ROC Curve Analysis', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT}/figure2_roc_curves.png', dpi=200, bbox_inches='tight')
plt.close()

# Print AUC summary
print(f"\n{'Modality':<20} {'Normal':>10} {'Mild':>10} {'Severe':>10} {'Macro':>10}")
print('-' * 55)
for mod, d in modality_results.items():
    pc = d['per_class']
    print(f"{mod:<20} {pc[0]:>10.3f} {pc[1]:>10.3f} {pc[2]:>10.3f} {d['macro']:>10.3f}")
print('Figure 2 saved.')
