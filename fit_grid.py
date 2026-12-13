import csv, zipfile, io, json
import xml.etree.ElementTree as ET
from grid import head, anchors, iou, decode, boxes
import torch, numpy as np
from model import TextureNet, gray, normalize, LABELS
from PIL import Image
import samples
import torch.nn.functional as F

torch.set_num_threads(3)
torch.manual_seed(42)
net = TextureNet().eval()
net.load_state_dict(torch.load("texture.pt", weights_only=True))
z = zipfile.ZipFile(samples.download())


def dataset(split):
    xs = []
    ys = []
    gt = []
    for r in csv.DictReader(open("results/split.csv")):
        if r["split"] != split:
            continue
        f = r["file"]
        xml = "/".join(
            f.split("/")[:2] + ["annotations", f.split("/")[-1][:-4] + ".xml"]
        )
        if xml not in z.NameToInfo:
            xml = next(n for n in z.namelist() if n.endswith("/" + xml.split("/")[-1]))
        y = torch.zeros(6, 6, 4, 6)
        rows = []
        for obj in ET.fromstring(z.read(xml)).findall("object"):
            b = torch.tensor(
                [
                    float(obj.findtext("bndbox/" + k)) / 200
                    for k in ["xmin", "ymin", "xmax", "ymax"]
                ]
            ).clamp(0, 1)
            wh = b[2:] - b[:2]
            if wh.min() <= 0:
                continue
            x1, y1 = ((b[:2] + b[2:]) * 3).long().clamp(0, 5)
            label = LABELS.index(obj.findtext("name").strip())
            rows.append([label, *b.tolist()])
            for a in ((wh / anchors).log().abs().sum(1)).argsort():
                t = y[y1, x1, a]
                if not t[4]:
                    t[:4] = b
                    t[4] = 1
                    t[5] = label
                    break
        gt.append(rows)
        ys.append(y)
        xs.append(gray(Image.open(io.BytesIO(z.read(f)))))
    with torch.no_grad():
        features = torch.cat(
            [
                net.features(normalize(t))
                for t in torch.tensor(np.stack(xs))[:, None].split(48)
            ]
        )
    return features, torch.stack(ys), gt


@torch.no_grad()
def evaluate(ds):
    x, _, truth = ds
    model.eval()
    preds = decode(model(x))
    tp = n = total = 0
    for pred, g in zip(zip(*preds), truth):
        rows = boxes(pred)
        total += len(g)
        n += len(rows)
        g = g.copy()
        for s, k, *b in rows:
            overlaps = [
                float(iou(torch.tensor(b), torch.tensor(r[1:]))) if k == r[0] else 0
                for r in g
            ]
            if max(overlaps, default=0) >= 0.5:
                tp += 1
                g.pop(int(np.argmax(overlaps)))
    return dict(
        tp=tp,
        predicted=n,
        actual=total,
        precision=tp / max(n, 1),
        recall=tp / total,
        f1=2 * tp / (n + total),
    )


model = head()
x, y, _ = dataset("train")
val = dataset("val")
opt = torch.optim.AdamW(model.parameters(), lr=0.003)
best = -1
for epoch in range(40):
    model.train()
    if epoch == 30:
        opt.param_groups[0]["lr"] = 0.0006
    for idx in torch.randperm(len(x)).split(64):
        p = x[idx]
        t = y[idx]
        for d in (0, 1):
            if torch.rand(()) < 0.5:
                p = p.flip(3 - d)
                t = t.flip(2 - d)
                t[..., [d, d + 2]] = 1 - t[..., [d + 2, d]]
        b, o, c = decode(model(p))
        mask = t[..., 4].bool()
        v = iou(b[mask], t[mask][:, :4])
        loss = (
            3 * (1 - v.mean())
            + F.cross_entropy(c[mask], t[mask][:, 5].long())
            + F.softplus(-o[mask]).mean()
            + 30 * F.softplus(o[~mask]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    if epoch % 2 == 1:
        report = evaluate(val)
        print(epoch + 1, report)
        if report["f1"] > best:
            best = report["f1"]
            best_epoch = epoch + 1
            torch.save(model.state_dict(), "detect.pt")
model.load_state_dict(torch.load("detect.pt", weights_only=True))
report = dict(
    epoch=best_epoch, validation=evaluate(val), test=evaluate(dataset("test"))
)
print(report)
json.dump(report, open("grid.json", "w"), indent=2)
