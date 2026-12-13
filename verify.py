"""Optional full reproduction check with the released checkpoint and Kaggle archive."""

import csv, sys, zipfile, io, json, hashlib
import torch
from PIL import Image
import numpy as np
from model import TextureNet, normalize, gray
from samples import verify, ROOT


def check(path):
    verify(path)
    torch.set_num_threads(3)
    model = TextureNet()
    model.load_state_dict(
        torch.load(ROOT / "texture.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    with zipfile.ZipFile(path) as z, open(ROOT / "results/split.csv") as fp:
        imgs = []
        for row in csv.DictReader(fp):
            if row["split"] != "test":
                continue
            im = Image.open(io.BytesIO(z.read(row["file"]))).convert("L")
            if hashlib.sha256(im.tobytes()).hexdigest() != row["sha256"]:
                raise ValueError(row["file"])
            imgs.append(gray(im))
    x = normalize(torch.tensor(np.stack(imgs))[:, None])
    with torch.no_grad():
        pred = torch.cat([model(b) for b in x.split(64)]).argmax(1).tolist()
    ref = json.loads((ROOT / "results/TextureNet.json").read_text())["predictions"]
    if pred != ref:
        raise ValueError("Predictions differ from saved evaluation")
    print(len(ref), "predictions verified")


if __name__ == "__main__":
    check(sys.argv[1])
