import torch, sys, json, copy
import numpy as np
from model import TextureNet, normalize, LABELS
from dataset import load
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from pathlib import Path


def evaluate(name, y, p):
    result = dict(
        accuracy=accuracy_score(y, p),
        macro_f1=f1_score(y, p, average="macro"),
        report=classification_report(
            y, p, target_names=LABELS, output_dict=True, zero_division=0
        ),
        matrix=confusion_matrix(y, p).tolist(),
        predictions=p.tolist(),
    )
    Path("results/" + name + ".json").write_text(json.dumps(result, indent=2))
    print(name, result["accuracy"], result["macro_f1"], flush=True)


def train(path):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    X, y, s = load(path)
    x = normalize(torch.tensor(X)[:, None])
    labels = torch.tensor(y)
    tr, va, te = [torch.tensor(np.where(s == k)[0]) for k in ("train", "val", "test")]
    print(len(tr), len(va), len(te), flush=True)
    net = TextureNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)
    best = -1
    hist = []
    for epoch in range(30):
        net.train()
        for idx in tr[torch.randperm(len(tr))].split(48):
            xb = x[idx]
            if torch.rand(1) < 0.5:
                xb = xb.flip(3)
            if torch.rand(1) < 0.5:
                xb = xb.flip(2)
            loss = torch.nn.functional.cross_entropy(net(xb), labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        sched.step()
        with torch.no_grad():
            out = torch.cat([net(x[i]) for i in va.split(64)])
            acc = float((out.argmax(1) == labels[va]).float().mean())
            val_loss = float(torch.nn.functional.cross_entropy(out, labels[va]))
        hist.append(dict(epoch=epoch + 1, accuracy=acc, loss=val_loss))
        print(epoch + 1, acc, val_loss, flush=True)
        if acc > best:
            best = acc
            best_epoch = epoch
            torch.save(net.state_dict(), "texture.pt")
        if epoch - best_epoch >= 7:
            break
    Path("results/history.json").write_text(json.dumps(hist))
    net.load_state_dict(torch.load("texture.pt", weights_only=True))
    with torch.no_grad():
        evaluate(
            "TextureNet",
            y[te],
            torch.cat([net(x[i]) for i in te.split(64)]).argmax(1).numpy(),
        )


if __name__ == "__main__":
    train(sys.argv[1])
