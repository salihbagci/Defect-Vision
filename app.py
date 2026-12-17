from pathlib import Path
import io, json, base64
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from model import gray, normalize, TextureNet, explain, LABELS, TR
import samples, baseline, grid

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="DefectVision", version="2.0")
torch.set_num_threads(2)
net = TextureNet()
net.load_state_dict(
    torch.load(ROOT / "texture.pt", map_location="cpu", weights_only=True)
)
net.eval()

svm = dict(np.load(ROOT / "svm.npz", allow_pickle=False))
detector = grid.head().eval()
detector.load_state_dict(
    torch.load(ROOT / "detect.pt", map_location="cpu", weights_only=True)
)


def png(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def analyze(raw):
    try:
        im = Image.open(io.BytesIO(raw))
        if (
            im.format not in ("JPEG", "PNG", "BMP", "WEBP")
            or im.width * im.height > 12000000
            or min(im.size) < 32
        ):
            raise ValueError()
        im = ImageOps.exif_transpose(im).convert("L")
    except (
        OSError,
        ValueError,
        Image.DecompressionBombError,
        UnidentifiedImageError,
    ) as exc:
        raise HTTPException(
            422, "En az 32 × 32, en çok 12 MP PNG, JPEG, BMP veya WebP seçin."
        ) from exc
    x = gray(im)
    probs, heat = explain(net, normalize(torch.from_numpy(x)[None, None]))
    with torch.no_grad():
        features = net.features(normalize(torch.from_numpy(x)[None, None]))
        detections = grid.boxes(grid.decode(detector(features)))
        embedding = torch.nn.functional.normalize(features.mean((2, 3)))[0].tolist()
    size = (448, 448)
    base = Image.fromarray(x).resize(size).convert("RGB")
    mask = Image.fromarray((heat * 255).astype("uint8")).resize(
        size, Image.Resampling.BILINEAR
    )
    colors = ImageOps.colorize(mask, "#172043", "#ffed71", mid="#fa5331")
    overlay = Image.composite(colors, base, mask.point(lambda a: a * 0.68))
    return dict(
        boxes=detections,
        embedding=embedding,
        svm=baseline.predict(baseline.descriptor(x), svm),
        top=int(probs.argmax()),
        scores=probs.tolist(),
        original=png(base),
        cam=png(overlay),
        flat=float(x.std()) < 3,
        shape=im.size,
    )


@app.post("/api/analyze")
def upload(file: UploadFile):
    raw = file.file.read(8_000_001)
    if len(raw) > 8_000_000:
        raise HTTPException(413, "8 MB sınırı aşıldı.")
    return analyze(raw)


@app.get("/api/results")
def results():
    models = {}
    for f in sorted((ROOT / "results").glob("*.json")):
        if f.stem == "history":
            continue
        d = json.loads(f.read_text())
        models[f.stem] = {k: d[k] for k in ["accuracy", "macro_f1", "matrix", "report"]}
    return dict(
        detection=json.loads((ROOT / "grid.json").read_text())["test"],
        labels=TR,
        classes=LABELS,
        models=models,
        history=json.loads((ROOT / "results/history.json").read_text()),
    )


@app.post("/api/download")
def download():
    try:
        samples.download()
    except Exception as exc:
        raise HTTPException(
            502, "İndirme doğrulanamadı. README bölümündeki manuel yöntemi kullanın."
        ) from exc
    return available()


@app.get("/api/samples")
def available():
    return [p.name for p in sorted((ROOT / "data").glob("*.jpg"))]


@app.get("/api/sample/{name}")
def sample(name: str):
    if name not in available():
        raise HTTPException(404)
    return FileResponse(ROOT / "data" / name)


@app.get("/api/reference/{name}")
def reference(name: str):
    if name not in available():
        raise HTTPException(404)
    try:
        return samples.reference_boxes(name)
    except (ValueError, OSError, StopIteration):
        raise HTTPException(404)


@app.get("/health")
def health():
    return {"status": "ok", "scope": "six-class defect inspection prototype"}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True))
