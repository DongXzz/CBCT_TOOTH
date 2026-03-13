import matplotlib.pyplot as plt
import json

view = "pano"
with open(f'results/logs/log_{view}.json') as f:
    metrics = json.load(f)

# 获取epoch数量
epochs = range(1, len(metrics['train_loss']) + 1)

# 绘制train和test loss
plt.figure(figsize=(6, 6))

plt.subplot(2, 1, 1)
plt.plot(epochs, metrics['train_loss'], 'r-', label='Train Loss')
plt.plot(epochs, metrics['test_loss'], 'b-', label='Test Loss')
plt.title('Train and Test Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# 绘制train和test accuracy
plt.subplot(2, 1, 2)
plt.plot(epochs, metrics['train_acc'], 'r-', label='Train Accuracy')
plt.plot(epochs, metrics['test_acc'], 'b-', label='Test Accuracy')
plt.title('Train and Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# 调整子图之间的间距
plt.tight_layout()

plt.savefig(f'results/logs/log_{view}.png')
# 显示图表
plt.show()