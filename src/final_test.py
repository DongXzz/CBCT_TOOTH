import torch
import pandas as pd
import numpy as np
import os
from PIL import Image
from torchvision import transforms
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from tqdm import tqdm

from train_resnet import CBCTDataset, ThreeLayerCNN

class CBCTDatasetFinal(CBCTDataset):
    def __getitem__(self, idx):
        anno = self.annotation[idx]
        sample = Image.open(os.path.join('data', anno['image_path']))
        sample = sample.convert('RGB')
        # bbox = self.auto_bbox(sample, anno['view'], anno['image_path'])
        # xmin, ymin, xmax, ymax = bboxPerturbation(bbox, sample, max_translate=self.max_translate, max_scale=self.max_translate)
        
        # sample = crop(sample, ymin, xmin, ymax - ymin, xmax - xmin)

        target = anno['score']

        if self.transform:
            sample = self.transform(sample)

        return sample, target, anno
    
    def __len__(self):
        return len(self.annotation)
    

def print_metrics(preds, gts):
    acc = np.mean(np.array(preds) == np.array(gts)) * 100
    precision = precision_score(gts, preds, average='macro')
    recall = recall_score(gts, preds, average='macro')
    f1 = f1_score(gts, preds, average='macro')


    # Specificity
    cm = confusion_matrix(gts, preds)
    if cm.shape[0] == 2:  # binary case
        tn = cm[0, 0]
        fp = cm[0, 1]
        specificity = tn / (tn + fp + 1e-8)
    else:  # multiclass case: macro average specificity
        specificity_list = []
        for i in range(cm.shape[0]):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            tn = cm.sum() - (tp + fp + fn)
            specificity = tn / (tn + fp + 1e-8)
            specificity_list.append(specificity)
        specificity = np.mean(specificity_list)

    print(f"Accuracy    : {acc:.2f}%")
    print(f"Precision   : {precision:.4f}")
    print(f"Sensitivity : {recall:.4f}")
    print(f"Specificity : {specificity:.4f}")
    print(f"F1-Score    : {f1:.4f}")


def aggregate_preds(row):
    mode = "majority"

    if mode == "max":
        return max(row['pred_score'])
    elif mode == "majority":
        return max(pd.Series(row['pred_score']).mode())
    elif mode == "confidence":
        confidence = np.array(row['confidence']).sum(axis=0)
        return np.argmax(confidence)


    

# Main script
def main():
    num_classes = 3
    size = 64
    test_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
        
    views = ['pano', 'cross', 'lateral', 'frontal'] 
    results = []
    for view in views:
        # Load model
        model = ThreeLayerCNN(num_classes=num_classes, size=size)
        state_dict = torch.load(f'results/weights/model_{"_".join([view])}.pth')
        model.load_state_dict(state_dict)
        model.cuda()
        print(f"Loaded model for view: {view}")

        # Load test data
        testset = CBCTDatasetFinal(
            annotation_path="data/test.csv",
            transform=test_transform, 
            view=[view],
            max_translate=0,
            max_scale=0
        )

        testloader = torch.utils.data.DataLoader(testset, batch_size=1, shuffle=False, num_workers=0)
        print(f"Loaded test data for view: {view}")

        # Perform inference
        with torch.no_grad():
            for images, labels, anno in tqdm(testloader, desc=f"Testing {view}"):
                images = images.cuda()
                labels = labels.cuda()
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                confidence = torch.softmax(outputs, dim=1)
                res = anno.copy()
                res['patient_id'] = int(res['patient_id'])
                res['tooth_no'] = int(res['tooth_no'])
                res['view'] = res['view'][0]
                res['score'] = int(res['score'])
                res['image_path'] = res['image_path'][0]
                res['pred_score'] = predicted.item()
                res['confidence'] = confidence.cpu().numpy()
                results.append(res)
        

    # calculate per image results
    results = pd.DataFrame(results)
    preds = results['pred_score'].to_list()
    gts = results['score'].to_list()
    print("Per Image Results:")
    print_metrics(preds, gts)



    # calculate per tooth results
    per_tooth_results = results.groupby(['patient_id', 'tooth_no']).agg(list).reset_index()
    per_tooth_results['final_score'] = per_tooth_results['score'].apply(lambda x: max(pd.Series(x).mode()))
    per_tooth_results['final_pred_score'] = per_tooth_results.apply(lambda x: aggregate_preds(x), axis=1)
    per_tooth_preds = per_tooth_results['final_pred_score'].to_list()
    per_tooth_gts = per_tooth_results['final_score'].to_list()
    print("\nPer Tooth Results:")
    print_metrics(per_tooth_preds, per_tooth_gts)

    print('done')


if __name__ == "__main__":
    main()