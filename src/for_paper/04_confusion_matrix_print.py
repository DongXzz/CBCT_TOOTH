"""
Print confusion matrix from actual model predictions.
Reads from claude_outputs/test_predictions_per_image.csv.
"""
import pandas as pd
import numpy as np

df    = pd.read_csv('results/for_paper/test_predictions_per_image.csv')
names = ['Normal', 'Mild', 'Severe']

cm = np.zeros((3, 3), dtype=int)
for _, row in df.iterrows():
    cm[int(row['score']), int(row['pred'])] += 1

col_w  = 10
header = [''] + names + ['Total']

print('Actual \\ Predicted'.center(len(header) * col_w))
print('-' * (len(header) * col_w))
print(''.join(h.center(col_w) for h in header))
print('-' * (len(header) * col_w))
for i, name in enumerate(names):
    print(name.center(col_w) + ''.join(str(v).center(col_w) for v in cm[i]) + str(cm[i].sum()).center(col_w))
print('-' * (len(header) * col_w))
col_totals = cm.sum(axis=0)
print('Total'.center(col_w) + ''.join(str(v).center(col_w) for v in col_totals) + str(cm.sum()).center(col_w))
print(f"\nAccuracy: {np.diag(cm).sum()}/{cm.sum()} = {np.diag(cm).sum()/cm.sum()*100:.1f}%")
