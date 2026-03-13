'''
We selct 10 patients, 20 teeth from meta_data_jason.cs as test data.


'''

import pandas as pd
import os
import re
import glob
from pathlib import Path


def split_patient_view_tooth(s):
    match = re.match(r"(\d+)([A-Za-z]+)(\d+)", s)
    if match:
        return match.groups()
    else:
        return None  # 或者抛出错误，根据你需要处理的情况
    
def find_image_path_jason(row, img_dir):
    img_dir = Path(img_dir)
    score_type2letter = {
        'frontal': 'F',
        'pano': 'P',
        'lateral': 'LC',
        'cross': 'X'
    }

    patient_id = str(row['patient_id'])
    tooth_no = str(row['tooth_no'])
    letter = score_type2letter[row['view']]

    pattern = re.compile(rf"{patient_id}{letter}{tooth_no}\.jpg", re.IGNORECASE)

    for path in img_dir.glob(f"{patient_id}*{tooth_no}.jpg"):
        if pattern.fullmatch(path.name):
            return str(path)
    
    return None

def find_image_path_sandy(rel_path, img_dir):
    full_path = Path(os.path.join(img_dir, rel_path))
    return str(full_path) if full_path.exists() else None


def score_mapping(x):
    if x == 0:
        return 0
    elif x in [1, 2]:
        return 1
    elif x in [3, 4]:
        return 2
    else:
        return x 


def split_train_test(df, test_patient_count=10, random_state=42):
    test_patient_count_1 = test_patient_count*2//3
    # 先获取 final_score == 1 的患者 id（去重）
    patients_score_1 = df[df["final_score"] == 1]["patient_id"].drop_duplicates()

    if len(patients_score_1) > test_patient_count_1:
        patients_score_1 = patients_score_1.sample(n=test_patient_count_1, random_state=random_state)

    test_patient_count_2 = test_patient_count*2//6
    patients_score_2 = df[df["final_score"] == 2]["patient_id"].drop_duplicates()

    if len(patients_score_2) > test_patient_count_2:
        patients_score_2 = patients_score_2.sample(n=test_patient_count_2, random_state=random_state)
    test_patient_ids_12 = pd.concat([patients_score_1, patients_score_2]).unique()




    # 还差多少个 patient
    remaining = test_patient_count - len(test_patient_ids_12)

    # 从 final_score == 0 中取补足数
    patients_score_0 = df[df["final_score"] == 0]["patient_id"].drop_duplicates()
    if remaining > 0:
        patients_score_0 = patients_score_0[~patients_score_0.isin(test_patient_ids_12)]  # 去重
        patients_score_0 = patients_score_0.sample(n=min(remaining, len(patients_score_0)), random_state=random_state)
    else:
        patients_score_0 = pd.Series([], dtype=int)

    # 组合测试集 patient_id
    test_patient_ids = pd.concat([patients_score_1, patients_score_2, patients_score_0]).unique()
    assert len(test_patient_ids) == test_patient_count

    # 构建测试集和训练集
    df_test = df[df["patient_id"].isin(test_patient_ids)].reset_index(drop=True)
    df_train = df[~df["patient_id"].isin(test_patient_ids)].reset_index(drop=True)

    return df_train, df_test





path_sandy = "data/meta_data_sandy.csv"
path_jason = "data/meta_data_jason.csv"
img_dir_jason = "data/img_jason"
img_dir_sandy = "data/img_sandy"

# We first get all normal patients which are not in meta_data_jason.csv
df_jason = pd.read_csv(path_jason)
df_jason = df_jason[["Patient ID", "Tooth no.", "Frontal Score", "Pano Score", "Lat Ceph VO", "Cross VO", "Karolina"]]

img_names = os.listdir(img_dir_jason)
normal_patient_id_list = set()
for img_name in img_names:
    patient_view_tooth = split_patient_view_tooth(img_name.split('.')[0])
    if patient_view_tooth is None:
        continue
    patient, view, tooth = patient_view_tooth
    patient_id = int(patient)
    if patient_id >= 52:
        normal_patient_id_list.add(patient_id)
normal_patient_id_list = sorted(list(normal_patient_id_list))

df_normal = []
for normal_patient_id in normal_patient_id_list:
    df_normal.append({"Patient ID": normal_patient_id, "Tooth no.": 6, "Frontal Score": 0, "Pano Score": 0, "Lat Ceph VO": 0, "Cross VO": 0, "Karolina": 0})
    df_normal.append({"Patient ID": normal_patient_id, "Tooth no.": 11, "Frontal Score": 0, "Pano Score": 0, "Lat Ceph VO": 0, "Cross VO": 0, "Karolina": 0})
df_normal = pd.DataFrame(df_normal)

# Special case for patient 87
cols_to_update = ['Frontal Score', 'Pano Score', 'Lat Ceph VO', 'Cross VO', 'Karolina']
df_normal.loc[(df_normal['Patient ID'] == 87) & (df_normal['Tooth no.'] == 11), cols_to_update] = 4
df_normal.loc[(df_normal['Patient ID'] == 77) & (df_normal['Tooth no.'] == 11), cols_to_update] = 2

df_jason = pd.concat([df_jason, df_normal], ignore_index=True)

# Build Test data first.
df_jason.rename(columns={"Patient ID": "patient_id", "Tooth no.": "tooth_no", "Frontal Score": "frontal_score", "Pano Score": "pano_score", "Lat Ceph VO": "lateral_score", "Cross VO": "cross_score", "Karolina": "final_score"}, inplace=True)
score_cols = ['frontal_score', 'pano_score', 'lateral_score', 'cross_score', 'final_score']
df_jason[score_cols] = df_jason[score_cols].applymap(score_mapping)

# hold bad samples.
manual_train_patient_ids = [32, 33, 49, 104, 73, 93, 77]
df_train_jason_manual = df_jason[df_jason['patient_id'].isin(manual_train_patient_ids)]
df_jason = df_jason[~df_jason['patient_id'].isin(manual_train_patient_ids)]

df_train_jason, df_test_jason = split_train_test(df_jason)
df_train_jason = pd.concat([df_train_jason, df_train_jason_manual], ignore_index=True)

score_columns = ["frontal_score", "pano_score", "lateral_score", "cross_score"]

df_test = df_test_jason.melt(
    id_vars=["patient_id", "tooth_no"],
    value_vars=score_columns,
    var_name="view",
    value_name="score"
)
df_test['view'] = df_test['view'].apply(lambda x: x.split('_')[0].lower())
df_test['image_path'] = df_test.apply(lambda row: find_image_path_jason(row, img_dir_jason), axis=1)
assert df_test['image_path'].notnull().all(), "Some image paths are not found!"


# Build Train data.
df_train_jason = df_train_jason.melt(
    id_vars=["patient_id", "tooth_no"],
    value_vars=score_columns,
    var_name="view",
    value_name="score"
)
df_train_jason['view'] = df_train_jason['view'].apply(lambda x: x.split('_')[0].lower())
df_train_jason['image_path'] = df_train_jason.apply(lambda row: find_image_path_jason(row, img_dir_jason), axis=1)
assert df_train_jason['image_path'].notnull().all(), "Some image paths are not found!"

df_sandy = pd.read_csv(path_sandy, skiprows=1)
df_sandy.dropna(how='all', inplace=True)
df_sandy.dropna(axis=1, how='all', inplace=True)

df_sandy['image_path'] = df_sandy['old_path'].apply(find_image_path_sandy, img_dir=img_dir_sandy)
missing = df_sandy[df_sandy['image_path'].isnull()]
if not missing.empty:
    print(f"Warning: {len(missing)} image paths not found in Sandy's data, dropping:")
    print(missing)
    df_sandy = df_sandy[df_sandy['image_path'].notnull()]
df_sandy.drop(columns=['old_path'], inplace=True)
df_sandy['patient_id'] = df_sandy['patient_id'].astype(int)
df_sandy['tooth_no'] = None
sandy2jason_view_mapping = {
    'frontal': 'frontal',
    'pano': 'pano',
    'lateral': 'lateral',
    'cross sectional': 'cross'
}
df_sandy['view'] = df_sandy['view'].map(sandy2jason_view_mapping)
df_sandy['score'] = df_sandy['label'].astype(int)
df_sandy['score'] = df_sandy['score'].apply(score_mapping)
df_sandy = df_sandy[['patient_id', 'tooth_no', 'view', 'score', 'image_path']]

df_train = pd.concat([df_train_jason, df_sandy], ignore_index=True)

df_train['image_path'] = df_train['image_path'].str.replace('data/', '', regex=False)
df_test['image_path'] = df_test['image_path'].str.replace('data/', '', regex=False)

df_train.to_csv("train.csv", index=False)
df_test.to_csv("test.csv", index=False)

print("Train and test data have been saved to 'train.csv' and 'test.csv'.")