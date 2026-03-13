"""
Per-patient breakdown for Female, Male, and Age >= 18 groups.
"""
import pandas as pd

train = pd.read_csv('data/train.csv')
test  = pd.read_csv('data/test.csv')
xl    = pd.read_excel('data/IMPACTED CANINE POTENTIAL PATIENTS for male female, <18, >=18.xlsx')

all_imgs  = pd.concat([train, test], ignore_index=True)
img_count = all_imgs.groupby('patient_id').size().reset_index(name='n_images')

xl_clean = xl[['Patient number', 'Sex', 'Age @ Time of Radiograph']].dropna(subset=['Patient number']).copy()
xl_clean['Patient number'] = xl_clean['Patient number'].astype(int)
xl_clean.columns = ['patient_id', 'sex', 'age']
merged = xl_clean.merge(img_count, on='patient_id', how='inner')

for group_name, group_df in [
    ('Female (F)', merged[merged['sex'] == 'F']),
    ('Male (M)',   merged[merged['sex'] == 'M']),
    ('Age >= 18',  merged[merged['age'] >= 18]),
]:
    print(f"\n{'='*55}")
    print(f"  {group_name}  ({len(group_df)} patients, {group_df['n_images'].sum()} images total)")
    print(f"{'='*55}")
    print(f"{'Patient ID':>12} {'Age':>6} {'Sex':>5} {'# Images':>10}")
    print(f"{'-'*40}")
    for _, row in group_df.sort_values('patient_id').iterrows():
        print(f"{int(row['patient_id']):>12} {int(row['age']):>6} {row['sex']:>5} {int(row['n_images']):>10}")
    print(f"{'-'*40}")
    print(f"{'Total':>12} {'':>6} {'':>5} {group_df['n_images'].sum():>10}")
