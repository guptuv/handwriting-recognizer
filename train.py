"""Train the digit (MNIST) and letter (EMNIST Letters) models and export them to ONNX.

Run locally with:  pip install torch torchvision onnx onnxruntime && python train.py
GitHub Actions runs this automatically on every push (see .github/workflows/deploy.yml).
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

torch.manual_seed(0)
torch.set_num_threads(os.cpu_count() or 2)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
os.makedirs(OUT, exist_ok=True)
print('Using', device, '| writing models to', OUT, flush=True)


class Net(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1); self.b1 = nn.BatchNorm2d(32)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1); self.b2 = nn.BatchNorm2d(64)
        self.c3 = nn.Conv2d(64, 128, 3, padding=1); self.b3 = nn.BatchNorm2d(128)
        self.fc1 = nn.Linear(128 * 3 * 3, 256); self.drop = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, n_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.b1(self.c1(x))), 2)
        x = F.max_pool2d(F.relu(self.b2(self.c2(x))), 2)
        x = F.max_pool2d(F.relu(self.b3(self.c3(x))), 2)
        x = self.drop(F.relu(self.fc1(x.flatten(1))))
        return self.fc2(x)


def transpose(x):           # EMNIST images are stored transposed
    return x.transpose(1, 2)


def minus_one(y):           # EMNIST letter labels are 1..26
    return y - 1


def train(name, train_ds, test_ds, n_classes, epochs):
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2)
    test_dl = torch.utils.data.DataLoader(test_ds, batch_size=1000, num_workers=2)
    model = Net(n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, steps_per_epoch=len(train_dl), epochs=epochs)
    for epoch in range(epochs):
        model.train(); total = 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = F.cross_entropy(model(x), y)
            loss.backward(); opt.step(); sched.step(); total += loss.item()
        model.eval(); correct = 0
        with torch.no_grad():
            for x, y in test_dl:
                correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
        print(f'[{name}] epoch {epoch+1}/{epochs}  loss {total/len(train_dl):.4f}  '
              f'test acc {correct/len(test_ds)*100:.2f}%', flush=True)
    return model.cpu().eval()


def export(model, path):
    import onnxruntime as ort
    dummy = torch.zeros(1, 1, 28, 28)
    kw = dict(input_names=['input'], output_names=['logits'], dynamic_axes={'input': {0: 'batch'}}, opset_version=17)
    try:
        torch.onnx.export(model, dummy, path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, dummy, path, **kw)
    x = torch.randn(8, 1, 28, 28)
    with torch.no_grad():
        ref = model(x).numpy()
    out = ort.InferenceSession(path).run(None, {'input': x.numpy()})[0]
    print(f'{path}: {os.path.getsize(path)/1e6:.2f} MB, max diff vs PyTorch {np.abs(ref - out).max():.2e}', flush=True)


aug = dict(degrees=12, translate=(0.12, 0.12), scale=(0.85, 1.15), shear=8)

# Digits
d_norm = transforms.Normalize((0.1307,), (0.3081,))
d_train = datasets.MNIST('data', train=True, download=True,
                         transform=transforms.Compose([transforms.RandomAffine(**aug), transforms.ToTensor(), d_norm]))
d_test = datasets.MNIST('data', train=False, download=True,
                        transform=transforms.Compose([transforms.ToTensor(), d_norm]))
export(train('digits', d_train, d_test, 10, epochs=int(os.environ.get('DIGIT_EPOCHS', 4))),
       os.path.join(OUT, 'digits.onnx'))

# Letters
l_norm = transforms.Normalize((0.1722,), (0.3309,))
l_train = datasets.EMNIST('data', split='letters', train=True, download=True, target_transform=minus_one,
                          transform=transforms.Compose([transforms.RandomAffine(**aug), transforms.ToTensor(),
                                                        transforms.Lambda(transpose), l_norm]))
l_test = datasets.EMNIST('data', split='letters', train=False, download=True, target_transform=minus_one,
                         transform=transforms.Compose([transforms.ToTensor(), transforms.Lambda(transpose), l_norm]))
export(train('letters', l_train, l_test, 26, epochs=int(os.environ.get('LETTER_EPOCHS', 5))),
       os.path.join(OUT, 'letters.onnx'))
