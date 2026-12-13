import hashlib, zipfile, io, sys, csv
from PIL import Image
from pathlib import Path
from model import gray, LABELS
import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42


def load(path):
    rows = []
    seen = set()
    pixels = []
    with zipfile.ZipFile(path) as z:
        for f in sorted(z.namelist()):
            if not f.endswith(".jpg"):
                continue
            img = Image.open(io.BytesIO(z.read(f))).convert("L")
            digest = hashlib.sha256(img.tobytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            rows.append(
                [
                    f,
                    digest,
                    LABELS.index(f.split("/")[3]),
                    "test" if "/validation/" in f else "train",
                ]
            )
            pixels.append(gray(img))
    y = np.array([r[2] for r in rows])
    idx = np.array([i for i, r in enumerate(rows) if r[3] == "train"])
    _, val = train_test_split(idx, test_size=0.15, stratify=y[idx], random_state=SEED)
    for i in val:
        rows[i][3] = "val"
    Path("results").mkdir(exist_ok=True)
    with open("results/split.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["file", "sha256", "label", "split"])
        w.writerows(rows)
    sp = np.array([r[3] for r in rows])
    return np.stack(pixels), y, sp
