import pandas as pd
import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
import glob
import os
import json
import random
from torchvision import models
from torch.utils.data import Dataset, WeightedRandomSampler
from PIL import Image
from collections import Counter
import numpy as np
from typing import Any, Callable, cast, Dict, List, Optional, Tuple, Union
from torchvision.datasets.folder import ImageFolder, default_loader
from torchvision.transforms.functional import crop
from torch.optim import lr_scheduler
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix



def post_process_bbox(bbox, image):
    xmin, ymin, xmax, ymax = bbox['xmin'], bbox['ymin'], bbox['xmax'], bbox['ymax']
    xmin = max(1, xmin)
    ymin = max(1, ymin)
    xmax = min(image.width - 1, xmax)
    ymax = min(image.height - 1, ymax)
    return [int(xmin), int(ymin), int(xmax), int(ymax)]


def bboxPerturbation(bbox, image, max_translate=0.1, max_scale=0.1):
    xmin, ymin, xmax, ymax = post_process_bbox(bbox, image)

    x, y, width, height = xmin, ymin, xmax - xmin, ymax - ymin

    translate_x = random.uniform(-max_translate, max_translate)
    translate_y = random.uniform(-max_translate, max_translate)
    scale = random.uniform(1 - max_scale, 1 + max_scale)

    x += translate_x * image.width
    y += translate_y * image.height
    width *= scale
    height *= scale

    bbox_perturbed = {
        'xmin': x,
        'ymin': y,
        'xmax': x + width,
        'ymax': y + height
    }

    return post_process_bbox(bbox_perturbed, image)


class CBCTDataset(Dataset):
    def __init__(self, 
                 annotation_path, 
                 transform=None, 
                 view='all',
                 max_translate=0,
                 max_scale=0):
        self.annotation_path = annotation_path
        self.transform = transform
        self.view = view
        self.max_translate = max_translate
        self.max_scale = max_scale
        self.load_annotation()
        
    def load_annotation(self):
        annotation = pd.read_csv(self.annotation_path).to_dict(orient='records')
        # filter view
        annotation = [x for x in annotation if x['view'] in self.view]

        labels = [x['score'] for x in annotation]
        class_counts = np.bincount(labels)

        weights = 1. / class_counts
        self.sample_weights = weights[labels]

        self.annotation = annotation

    def auto_bbox(self, img, view, path):
        special_cases = {
            "img_sandy/CBCT_process/moderate/pano/29_Left.jpg": [0.15, 0.55, 0, 1/3],
            "img_sandy/CBCT_process/moderate/pano/29_Right.jpg": [0.15, 0.55, 2/3, 1],
            "img_sandy/CBCT_process/mild/pano/23_Left.jpg": [0.15, 0.55, 0, 1/3],
            "img_sandy/CBCT_process/mild/pano/26_Right.jpg": [0.15, 0.55, 2/3, 1],
            "img_sandy/CBCT more images new/19 pano l.jpg.jpg": [0.15, 0.55, 0, 1/3],
            "img_sandy/CBCT_process/mild/pano/26_Left.jpg": [0.15, 0.55, 0, 1/3],
            "img_sandy/CBCT_process/mild/pano/23_Right.jpg": [0.15, 0.55, 2/3, 1],
            "img_sandy/CBCT_process/severe/pano/7_Left.jpg": [0.15, 0.55, 0, 1/3],
            "img_sandy/CBCT more images new/19 pano r.jpg.jpg": [0.15, 0.55, 2/3, 1],
            "img_jason/39P6.jpg": [0.25, 0.65, 2/3, 1],
            "img_jason/40P6.jpg": [0.15, 0.5, 2/3, 1],
            "img_jason/49P6.jpg": [0.25, 0.65, 2/3, 1],
            "img_jason/47P6.jpg": [0.25, 0.65, 2/3, 1],
            "img_jason/47P11.jpg": [0.25, 0.65, 0, 1/3],
        }
        width, height = img.size
        if path in special_cases:
            CROP_TOP, CROP_BOT, CROP_LEFT, CROP_RIGHT = special_cases[path]
        else:
            if view == 'pano':
                CROP_TOP = 0.15
                CROP_BOT = 0.55

                left_half = img.crop((0, 0, width // 2, height))
                right_half = img.crop((width // 2, 0, width, height))
                left_array = np.array(left_half)
                right_array = np.array(right_half)

                left_sum = np.sum(left_array)
                right_sum = np.sum(right_array)

                if left_sum > right_sum:
                    CROP_LEFT = 0
                    CROP_RIGHT = 1/3
                else:
                    CROP_LEFT = 2/3
                    CROP_RIGHT = 1
            elif view == 'frontal':
                CROP_TOP = 0.3
                CROP_BOT = 0.8

                left_half = img.crop((0, 0, width // 2, height))
                right_half = img.crop((width // 2, 0, width, height))
                left_array = np.array(left_half)
                right_array = np.array(right_half)

                left_sum = np.sum(left_array)
                right_sum = np.sum(right_array)

                if left_sum > right_sum:
                    CROP_LEFT = 0
                    CROP_RIGHT = 0.5
                else:
                    CROP_LEFT = 0.5
                    CROP_RIGHT = 1
            elif view == 'lateral':
                CROP_TOP = 0.3
                CROP_BOT = 0.7
                CROP_LEFT = 0.5
                CROP_RIGHT = 0.9


        bbox = {
            'xmin': CROP_LEFT * width,
            'ymin': CROP_TOP * height,
            'xmax': CROP_RIGHT * width,
            'ymax': CROP_BOT * height
        }
        return bbox
            
            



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

        return sample, target
    
    def __len__(self):
        return len(self.annotation)


class ThreeLayerCNN(nn.Module):
    def __init__(self, num_classes, size):
        super(ThreeLayerCNN, self).__init__()
        self.size = size
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.conv3 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * size//8 * size//8, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv1(x)))
        x = self.pool(nn.functional.relu(self.conv2(x)))
        x = self.pool(nn.functional.relu(self.conv3(x)))
        x = x.view(-1, 32 * self.size//8 * self.size//8)
        x = nn.functional.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class WeightedImageFolder(ImageFolder):
    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        loader: Callable[[str], Any] = default_loader,
        is_valid_file: Optional[Callable[[str], bool]] = None,
    ):
        super(WeightedImageFolder, self).__init__(root, transform, target_transform, loader, is_valid_file)
        self.labels = [y for x, y in self.samples]
        class_sample_count = np.array([len([label for label in self.labels if label == t]) for t in range(2)])
        weight = 1. / class_sample_count
        self.samples_weight = np.array([weight[t] for t in self.labels])


def eval_one_view(testloader, return_detail=False):
    model.eval()
    correct = 0
    total = 0
    gts = []
    preds = []
    outputs_list = []
    test_loss_list = []

    with torch.no_grad():
        for images, labels in testloader:
            images = images.cuda()
            labels = labels.cuda()
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss_list.append(loss.item())

            _, predicted = torch.max(outputs.data, 1)
            gts.extend(labels.tolist())
            preds.extend(predicted.tolist())
            outputs_list.append(outputs.cpu().numpy())
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    acc = 100 * correct / total
    avg_loss = sum(test_loss_list) / len(testloader)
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
    if return_detail:
        return avg_loss, acc, precision, recall, f1
    return avg_loss, acc


if __name__ == '__main__':
    EVAL_ONLY = True


    seed_value = 42
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    size = 64
    num_classes = 3
    
    view = ['lateral']

    train_transform = transforms.Compose([
        transforms.Resize((size, size)),
        # transforms.RandomHorizontalFlip(),
        # transforms.RandomRotation(degrees=20),
        # transforms.CenterCrop(224),
        transforms.ToTensor(),
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    
    trainset = CBCTDataset(
        annotation_path="data/train.csv",
        transform=train_transform,
        view=view,
        max_translate=0,
        max_scale=0
    )

    testset = CBCTDataset(
        annotation_path="data/test.csv",
        transform=test_transform,
        view=view,
        max_translate=0,
        max_scale=0
    )

    batch_size = len(trainset)
    sample_weights = trainset.sample_weights
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    # trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=0, drop_last=True)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=0, drop_last=True, sampler=sampler)
    testloader = torch.utils.data.DataLoader(testset, batch_size=1, shuffle=False, num_workers=0)

    
    # resnet = models.resnet18(pretrained=True)

    # for param in resnet.parameters():
    #     param.requires_grad = False

    # num_ftrs = resnet.fc.in_features
    # resnet.fc = nn.Linear(num_ftrs, num_classes)
    # model = resnet

    model = ThreeLayerCNN(num_classes=num_classes, size=size)

    num_epochs = 200
    criterion = nn.CrossEntropyLoss()
    # optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    model.cuda()
    
    if EVAL_ONLY:
        state_dict = torch.load(f'results/weights/model_{"_".join(view)}.pth')
        model.load_state_dict(state_dict)
        test_loss, test_acc, precision, recall, f1 = eval_one_view(testloader, return_detail=True)
    else:
        train_loss_list = []
        train_acc_list = []
        test_loss_list = []
        test_acc_list = []

        print(f"{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc (%)':>13} | {'Test Loss':>10} | {'Test Acc (%)':>13} | {'Precision':>9} | {'Recall':>7} | {'F1':>5}")
        print("-" * 90)

        for epoch in range(num_epochs):
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for i, data in enumerate(trainloader, 0):
                inputs, labels = data
                inputs = inputs.cuda()
                labels = labels.cuda()

                optimizer.zero_grad()
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                running_loss += loss.item()

            train_loss = running_loss / len(trainloader)
            train_acc = 100 * correct / total
            train_loss_list.append(train_loss)
            train_acc_list.append(train_acc)

            # Evaluate
            test_loss, test_acc, precision, recall, f1 = eval_one_view(testloader, return_detail=True)
            test_loss_list.append(test_loss)
            test_acc_list.append(test_acc)

            is_best = ''
            if test_acc >= max(test_acc_list):
                torch.save(model.state_dict(), f'results/weights/model_{"_".join(view)}.pth')
                is_best = ' <-- best'
            if epoch == num_epochs - 1:
                torch.save(model.state_dict(), f'results/weights/model_final_{"_".join(view)}.pth')

            print(f"{epoch+1:5d} | {train_loss:10.4f} | {train_acc:13.2f} | {test_loss:10.4f} | {test_acc:13.2f} | {precision:9.4f} | {recall:7.4f} | {f1:5.4f}{is_best}")

        print("\nSummary:")
        print(f"Best Test Acc:  {max(test_acc_list):.2f}% at epoch {test_acc_list.index(max(test_acc_list)) + 1}")
        print(f"Best Test Loss: {min(test_loss_list):.4f} at epoch {test_loss_list.index(min(test_loss_list)) + 1}")


        import json
        with open(f'results/logs/log_{"_".join(view)}.json', 'w') as f:
            d = {
                'train_loss': train_loss_list,
                'train_acc': train_acc_list,
                'test_loss': test_loss_list,
                'test_acc': test_acc_list,

            }
            json.dump(d, f)
        