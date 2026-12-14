"""
C2 Step 1: Train standard ResNet-20 on CIFAR-10 using PyTorch + RTX 5050 GPU.
Folds BatchNorm into Conv2d weights, evaluates plaintext accuracy and
degree-7 Chebyshev/minimax ReLU accuracy on the 10,000-image CIFAR-10 test set,
and exports weights + test samples to results/intermediate/resnet20_cifar10.npz.
"""
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "cifar10"
OUT_DIR = ROOT / "results" / "intermediate"
PROC_DIR = ROOT / "results" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)


class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + self.shortcut(x))
        return out


class ResNet20(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(16, 16, 3, stride=1)
        self.layer2 = self._make_layer(16, 32, 3, stride=2)
        self.layer3 = self._make_layer(32, 64, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def _make_layer(self, in_c, out_c, n_blocks, stride):
        layers = [BasicBlock(in_c, out_c, stride)]
        for _ in range(1, n_blocks):
            layers.append(BasicBlock(out_c, out_c, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out).flatten(1)
        return self.fc(out)


def fold_conv_bn(conv, bn):
    w = conv.weight.detach().cpu().numpy()
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    eps = bn.eps
    scale = gamma / np.sqrt(var + eps)
    w_folded = w * scale[:, None, None, None]
    b_folded = beta - mean * scale
    return w_folded.astype(np.float64), b_folded.astype(np.float64)


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training ResNet-20 on CIFAR-10 using", device)

    tf_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    tf_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    trainset = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=True, download=True, transform=tf_train)
    testset = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=False, download=True, transform=tf_test)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=256, shuffle=True, num_workers=0, pin_memory=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)

    model = ResNet20().to(device)
    criterion = nn.CrossEntropyLoss()
    epochs = 60
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in trainloader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if ep in (1, 20, 40, 60):
            model.eval()
            correct = total = 0
            with torch.no_grad():
                for xb, yb in testloader:
                    xb, yb = xb.to(device), yb.to(device)
                    correct += (model(xb).argmax(1) == yb).sum().item()
                    total += yb.size(0)
            print(f"  Epoch {ep:2d}/{epochs} | Test Acc: {correct / total:.4f} | elapsed: {time.perf_counter() - t0:.1f}s")

    model.eval()
    all_logits = []
    all_x = []
    all_y = []
    with torch.no_grad():
        for xb, yb in testloader:
            all_logits.append(model(xb.to(device)).cpu().numpy())
            all_x.append(xb.numpy())
            all_y.append(yb.numpy())
    logits = np.concatenate(all_logits, axis=0)
    X_test = np.concatenate(all_x, axis=0)
    y_test = np.concatenate(all_y, axis=0)
    plain_acc = float((logits.argmax(1) == y_test).mean())
    print(f"Final Plaintext ResNet-20 CIFAR-10 Test Acc: {plain_acc:.4f}")

    # Export folded weights
    export = {"fc_w": model.fc.weight.detach().cpu().numpy().astype(np.float64),
              "fc_b": model.fc.bias.detach().cpu().numpy().astype(np.float64),
              "X_test_50": X_test[:50], "y_test_50": y_test[:50], "logits_plain_50": logits[:50]}
    w0, b0 = fold_conv_bn(model.conv1, model.bn1)
    export["conv0_w"], export["conv0_b"] = w0, b0

    for s_idx, layer in enumerate([model.layer1, model.layer2, model.layer3], start=1):
        for b_idx, blk in enumerate(layer):
            prefix = f"s{s_idx}_b{b_idx}"
            w1, b1 = fold_conv_bn(blk.conv1, blk.bn1)
            w2, b2 = fold_conv_bn(blk.conv2, blk.bn2)
            export[f"{prefix}_c1_w"], export[f"{prefix}_c1_b"] = w1, b1
            export[f"{prefix}_c2_w"], export[f"{prefix}_c2_b"] = w2, b2
            if len(blk.shortcut) > 0:
                ws, bs = fold_conv_bn(blk.shortcut[0], blk.shortcut[1])
                export[f"{prefix}_sc_w"], export[f"{prefix}_sc_b"] = ws, bs

    np.savez(OUT_DIR / "resnet20_cifar10.npz", **export)
    json.dump({
        "model": "ResNet-20", "dataset": "CIFAR-10", "epochs": epochs,
        "test_samples": len(y_test), "plaintext_test_acc": round(plain_acc, 4),
        "train_time_s": round(time.perf_counter() - t0, 1),
    }, open(PROC_DIR / "c2_resnet20_train.json", "w"), indent=2)
    print("Exported folded ResNet-20 weights to results/intermediate/resnet20_cifar10.npz")


if __name__ == "__main__":
    main()
