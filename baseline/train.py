import torch
import torch.nn as nn
from sklearn.metrics import f1_score

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
    return total_loss / len(loader.dataset)

def evaluate(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    preds, labels, total_loss = [], [], 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += criterion(out, y).item() * len(y)
            preds += out.argmax(1).cpu().tolist()
            labels += y.cpu().tolist()
    acc = sum(p == l for p, l in zip(preds, labels)) / len(labels)
    f1 = f1_score(labels, preds)
    return total_loss / len(labels), acc, f1
