"""
Count total images by sex (F/M) and age group (<18 / >=18).
Outputs a summary table.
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

female = merged[merged['sex'] == 'F']['n_images'].sum()
male   = merged[merged['sex'] == 'M']['n_images'].sum()
u18    = merged[merged['age'] <  18]['n_images'].sum()
ge18   = merged[merged['age'] >= 18]['n_images'].sum()

print(f"{'Category':<15} {'# Patients':>12} {'# Images':>10}")
print("-" * 40)
print(f"{'Female':<15} {(merged['sex']=='F').sum():>12} {female:>10}")
print(f"{'Male':<15}   {(merged['sex']=='M').sum():>12} {male:>10}")
print(f"{'Age < 18':<15} {(merged['age']<18).sum():>12} {u18:>10}")
print(f"{'Age >= 18':<15} {(merged['age']>=18).sum():>12} {ge18:>10}")
print(f"{'Total':<15} {len(merged):>12} {merged['n_images'].sum():>10}")
