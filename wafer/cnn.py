"""A small CNN for 48x48 wafer maps, trained with PyTorch.

Input: 2 channels, "is this cell on the wafer" and "is this die defective".
Imbalance: 85% of labelled wafers are "none" and Near-full has 149 examples.
Two ways of handling it are compared:
- plain: ordinary cross-entropy;
- weighted: each class's loss is weighted by 1/sqrt(class frequency), so rare
  patterns count for more without letting 149 Near-full wafers dominate.
Augmentation: random 90-degree rotations and flips. These are physically
valid for a wafer: a scratch rotated is still a scratch.
"""
import time

import numpy as np
import torch
from torch import nn

from wafer import config
from wafer.metrics import score

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class WaferCNN(nn.Module):
    def __init__(self, n_classes=len(config.CLASSES)):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU())

        self.block1, self.block2, self.block3 = block(2, 32), block(32, 64), block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(128, n_classes))

    def features(self, x):
        """The last convolution's output; Grad-CAM looks at this."""
        x = self.pool(self.block1(x))   # 48 -> 24
        x = self.pool(self.block2(x))   # 24 -> 12
        return self.block3(x)           # 12 x 12

    def forward(self, x):
        return self.head(self.features(x))


def to_tensor(maps):
    """0/1/2 maps -> float tensor with 2 channels (wafer, defect)."""
    maps = torch.as_tensor(maps)
    return torch.stack([(maps > 0).float(), (maps == 2).float()], dim=1)


def augment(x):
    """Random rotation by 0/90/180/270 degrees and random flip, per batch."""
    x = torch.rot90(x, k=int(torch.randint(0, 4, (1,))), dims=(2, 3))
    if torch.rand(1) < 0.5:
        x = torch.flip(x, dims=(3,))
    return x


def class_weights(y, n_classes=len(config.CLASSES)):
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = 1.0 / np.sqrt(counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def predict(model, maps, batch=1024):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(maps), batch):
            out.append(model(to_tensor(maps[i:i + batch]).to(DEVICE)).argmax(1).cpu())
    return torch.cat(out).numpy()


def train(d, weighted=True, epochs=12, batch=256, lr=2e-3, log=print):
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    tr = d["split"] == "train"
    va = d["split"] == "val"
    x_train, y_train = d["maps"][tr], d["y"][tr]
    model = WaferCNN().to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train).to(DEVICE) if weighted else None)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(x_train) / batch)))

    best_f1, best_state, history = -1.0, None, []
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(x_train))
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            x = augment(to_tensor(x_train[idx])).to(DEVICE)
            y = torch.as_tensor(y_train[idx]).to(DEVICE)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
            sched.step()
        val_f1 = score(d["y"][va], predict(model, d["maps"][va]))["macro_f1"]
        history.append(val_f1)
        log(f"  epoch {epoch:2d}: validation macro F1 {val_f1:.3f} ({time.time() - start:.0f} s)")
        if val_f1 > best_f1:   # keep the epoch that did best on validation, not on test
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, {"val_history": history, "best_val_f1": best_f1,
                   "train_seconds": time.time() - start}


def test(model, d):
    te = d["split"] == "test"
    pred = predict(model, d["maps"][te])
    result = score(d["y"][te], pred)
    result["pred"] = pred
    return result
