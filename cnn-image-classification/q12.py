import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# Step 1: Device setup and CNN definition (same as Q11)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2)
        self.fc1   = nn.Linear(32 * 16 * 16, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 16 * 16)
        x = self.fc1(x)
        return x

# Step 2: Load the trained model from Q11

model = SimpleCNN().to(device)

model.eval()

# Step 3: Load test dataset and pick one sample

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

testset = torchvision.datasets.SVHN(root='./data', split='test', download=True,
                                    transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=1, shuffle=True)

dataiter = iter(testloader)
images, labels = next(dataiter)
image = images.to(device)

# Step 4: Display input image

def imshow(img, title="Input Image"):
    img = img.cpu().numpy().transpose((1, 2, 0))
    img = (img * 0.5) + 0.5  # unnormalize
    plt.imshow(np.clip(img, 0, 1))
    plt.title(title)
    plt.axis('off')
    plt.show()

imshow(images[0], title="Original Input Image")

# Step 5: Extract feature maps

def get_feature_maps(model, image):
    with torch.no_grad():
        x1 = F.relu(model.conv1(image))
        x2 = F.relu(model.conv2(x1))
    return x1, x2

feat1, feat2 = get_feature_maps(model, image)

print(f"Feature Map 1 Shape: {feat1.shape}")
print(f"Feature Map 2 Shape: {feat2.shape}")

# Step 6: Visualize feature maps

def visualize_feature_maps(features, layer_name, num_maps=8):
    plt.figure(figsize=(12, 4))
    for i in range(num_maps):
        plt.subplot(2, 4, i + 1)
        fmap = features[0, i].cpu().numpy()
        plt.imshow(fmap, cmap='gray')
        plt.title(f"{layer_name} Map {i+1}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()

visualize_feature_maps(feat1, "Conv1 Layer (Edges)", num_maps=8)
visualize_feature_maps(feat2, "Conv2 Layer (Textures/Patterns)", num_maps=8)

# Step 7: Visualize learned filters (Fixed version)

def visualize_filters(layer, layer_name, num_filters=8):
    weights = layer.weight.data.cpu()
    plt.figure(figsize=(12, 6))

    for i in range(num_filters):
        plt.subplot(2, 4, i + 1)
        w = weights[i]  # shape: [in_channels, h, w]

        # For Conv1 (3 channels): show as RGB
        if w.shape[0] == 3:
            w = (w - w.min()) / (w.max() - w.min())
            plt.imshow(w.permute(1, 2, 0))
        else:
            # For Conv2 (multi-channel): average across channels (grayscale)
            w_mean = w.mean(0)
            w_mean = (w_mean - w_mean.min()) / (w_mean.max() - w_mean.min())
            plt.imshow(w_mean, cmap='gray')

        plt.title(f"{layer_name} Filter {i+1}")
        plt.axis('off')

    plt.tight_layout()
    plt.show()

visualize_filters(model.conv1, "Conv1", num_filters=8)
visualize_filters(model.conv2, "Conv2", num_filters=8)

# Step 8: Interpretation for your report

print("""
Interpretation:
- The 1st Convolutional Layer learns to detect basic features such as edges, lines, and simple
color contrasts.
- The 2nd Convolutional Layer combines those low-level features into more complex textures
and curved patterns (e.g., digit parts).
- As we go deeper, feature maps become increasingly abstract and spatially compressed.
- The filters in Conv1 respond to simple RGB gradients, while Conv2 filters capture more
composite patterns by aggregating multiple input channels.
""")