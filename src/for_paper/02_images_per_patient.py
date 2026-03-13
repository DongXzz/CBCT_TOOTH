"""
Count images per patient (train / test / total).
Saves result to claude_outputs/images_per_patient.csv.
"""
import pandas as pd

train = pd.read_csv('data/train.csv')
test  = pd.read_csv('data/test.csv')

all_imgs = pd.concat([train, test], ignore_index=True)
all_imgs['split'] = ['train'] * len(train) + ['test'] * len(test)

summary = all_imgs.groupby(['patient_id', 'split']).size().unstack(fill_value=0)
summary['total'] = summary.sum(axis=1)
summary = summary.reset_index().sort_values('patient_id')

summary.to_csv('results/for_paper/images_per_patient.csv', index=False)
print(summary.to_string(index=False))
