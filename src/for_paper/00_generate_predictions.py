"""
Run inference on test set and save per-image predictions.
Saves to results/for_paper/test_predictions_per_image.csv.
Must be run from the project root: python src/for_paper/00_generate_predictions.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import pandas as pd
import numpy as np
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from train_resnet import CBCTDataset, ThreeLayerCNN


class CBCTDatasetFinal(CBCTDataset):
    def __getitem__(self, idx):
        anno = self.annotation[idx]
        sample = Image.open(os.path.join('data', anno['image_path'])).convert('RGB')
        target = anno['score']
        if self.transform:
            sample = self.transform(sample)
        return sample, target, anno


def main():
    num_classes = 3
    size = 64
    test_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])

    views = ['pano', 'cross', 'lateral', 'frontal']
    rows = []

    for view in views:
        model = ThreeLayerCNN(num_classes=num_classes, size=size)
        model.load_state_dict(torch.load(f'results/weights/model_{view}.pth'))
        model.cuda()
        model.eval()
        print(f"Loaded model: {view}")

        testset = CBCTDatasetFinal(
            annotation_path="data/test.csv",
            transform=test_transform,
            view=[view],
            max_translate=0,
            max_scale=0,
        )
        testloader = torch.utils.data.DataLoader(testset, batch_size=1, shuffle=False, num_workers=0)

        with torch.no_grad():
            for images, labels, anno in tqdm(testloader, desc=view):
                outputs = model(images.cuda())
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
                pred  = int(probs.argmax())
                rows.append({
                    'patient_id': int(anno['patient_id']),
                    'tooth_no':   int(anno['tooth_no']),
                    'view':       anno['view'][0],
                    'score':      int(anno['score']),
                    'prob_0':     probs[0],
                    'prob_1':     probs[1],
                    'prob_2':     probs[2],
                    'pred':       pred,
                })

    df = pd.DataFrame(rows)
    out = 'results/for_paper/test_predictions_per_image.csv'
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")


if __name__ == '__main__':
    main()
