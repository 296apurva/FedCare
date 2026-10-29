import os, random
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES = ["NORMAL", "PNEUMONIA"]

# Same size and look for every image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def list_images(folder):
    items = []
    for label, name in enumerate(CLASSES):
        d = os.path.join(folder, name)
        for f in os.listdir(d):
            items.append((os.path.join(d, f), label))
    return items

def split_train_val(items, val_frac=0.15, seed=42):
    rng = random.Random(seed)
    items = items[:]
    rng.shuffle(items)
    n_val = int(len(items) * val_frac)
    return items[n_val:], items[:n_val]

class XrayDataset(Dataset):
    def __init__(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("L")
        return transform(img), label
