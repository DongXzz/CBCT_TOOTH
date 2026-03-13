"""
Figure 6 — Grad-CAM heatmap using the actual trained panoramic model.
Shows one example per severity class (Normal / Mild / Severe).
Each row: Original | Grad-CAM | Overlay
Saves to claude_outputs/figure6_gradcam.png.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

OUT = 'results/for_paper'

EXAMPLES = [
    {'path': 'data/img_jason/74P6.jpg',  'score': 0, 'label': 'Normal',  'patient': 'P74, Tooth #6'},
    {'path': 'data/img_jason/38P11.jpg', 'score': 1, 'label': 'Mild',    'patient': 'P38, Tooth #11'},
    {'path': 'data/img_jason/47P6.jpg',  'score': 2, 'label': 'Severe',  'patient': 'P47, Tooth #6'},
]
CLASS_NAMES = ['Normal', 'Mild', 'Severe']


class ThreeLayerCNN(nn.Module):
    def __init__(self, num_classes=3, size=64):
        super().__init__()
        self.size = size
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.conv3 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2)
        self.fc1   = nn.Linear(32 * size//8 * size//8, 256)
        self.fc2   = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 32 * self.size//8 * self.size//8)
        return self.fc2(F.relu(self.fc1(x)))


def gradcam(model, img_path, transform):
    orig = Image.open(img_path).convert('RGB')
    inp  = transform(orig).unsqueeze(0).clone().detach().requires_grad_(True)

    act_d, grd_d = {}, {}
    h1 = model.conv3.register_forward_hook(lambda m, i, o: act_d.update({'c': o.detach()}))
    h2 = model.conv3.register_full_backward_hook(lambda m, gi, go: grd_d.update({'c': go[0].detach()}))

    logits = model(inp)
    pred   = logits.argmax(1).item()
    logits[0, pred].backward()
    h1.remove(); h2.remove()

    act = act_d['c'][0]; grd = grd_d['c'][0]
    w   = grd.mean(dim=(1, 2))
    cam = torch.relu(sum(wi * ai for wi, ai in zip(w, act))).numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    orig_np = np.array(orig)
    H, W    = orig_np.shape[:2]
    cam_up  = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)) / 255.0
    heatmap = plt.cm.jet(cam_up)[:, :, :3]
    overlay = np.clip(0.55 * orig_np / 255.0 + 0.45 * heatmap, 0, 1)

    return orig_np, cam_up, overlay, pred


size  = 64
model = ThreeLayerCNN()
model.load_state_dict(torch.load('results/weights/model_pano.pth', map_location='cpu'))
model.eval()
transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])

n_rows = len(EXAMPLES)
fig, axes = plt.subplots(n_rows, 3, figsize=(13, 4.5 * n_rows))

col_titles = ['Original CBCT\n(Panoramic View)', 'Grad-CAM\nActivation Map', 'Overlay\n(Heatmap + Image)']
for j, title in enumerate(col_titles):
    axes[0, j].set_title(title, fontsize=12, fontweight='bold', pad=10)

for row, ex in enumerate(EXAMPLES):
    orig_np, cam_up, overlay, pred = gradcam(model, ex['path'], transform)
    pred_name = CLASS_NAMES[pred]
    correct   = '✓' if pred == ex['score'] else '✗'

    # Row label
    axes[row, 0].set_ylabel(
        f"GT: {ex['label']}\n{ex['patient']}",
        fontsize=11, fontweight='bold', labelpad=10
    )

    axes[row, 0].imshow(orig_np); axes[row, 0].axis('off')
    axes[row, 0].text(0.5, -0.04,
        f"Predicted: {pred_name} {correct}",
        transform=axes[row, 0].transAxes, ha='center', fontsize=10,
        color='#1B5E20' if pred == ex['score'] else '#B71C1C', style='italic')

    im = axes[row, 1].imshow(cam_up, cmap='jet', vmin=0, vmax=1)
    axes[row, 1].axis('off')
    plt.colorbar(im, ax=axes[row, 1], fraction=0.046, pad=0.04).set_label('Activation', fontsize=8)

    axes[row, 2].imshow(overlay); axes[row, 2].axis('off')
    axes[row, 2].text(0.5, -0.04, 'Red = high AI attention',
        transform=axes[row, 2].transAxes, ha='center', fontsize=10,
        color='#C62828', style='italic')

plt.suptitle('Figure 6 — AI Attention Heatmap (Grad-CAM)', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{OUT}/figure6_gradcam.png', dpi=200, bbox_inches='tight')
plt.close()
print('Figure 6 saved.')
