"""Optional dataset download, pinned by digest. No archive extraction to arbitrary paths."""

import hashlib, zipfile, csv, tempfile, shutil
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = "https://www.kaggle.com/api/v1/datasets/download/kaustubhdikshit/neu-surface-defect-database"
SHA = "2ccaff85d88567c52708c2f9dc4dec10cff8650749df2984f03b38716998460f"


def verify(file):
    with open(file, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Arşiv sürümü değişmiş. Dosya özeti uyuşmuyor.")


def download():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    file = data / "neu.zip"
    if not file.exists():
        with tempfile.TemporaryDirectory(dir=data) as folder:
            temp = Path(folder) / "data.zip"
            with urlopen(URL, timeout=90) as r, temp.open("wb") as f:
                for chunk in iter(lambda: r.read(65536), b""):
                    f.write(chunk)
                    if f.tell() > 32_000_000:
                        raise ValueError("Dosya boyutu sınırı aşıldı.")
            verify(temp)
            temp.replace(file)
    verify(file)
    with zipfile.ZipFile(file) as z, open(ROOT / "results/split.csv") as manifest:
        for r in csv.DictReader(manifest):
            if r["split"] == "test":
                out = data / (Path(r["file"]).name)
                out.write_bytes(z.read(r["file"]))
    return file


if __name__ == "__main__":
    print(download())


def reference_boxes(name):
    """Read optional sample annotation without passing its filename to inference."""
    import xml.etree.ElementTree as ET
    from model import LABELS

    archive = ROOT / "data/neu.zip"
    verify(archive)
    with zipfile.ZipFile(archive) as z:
        suffix = "/annotations/" + Path(name).stem + ".xml"
        path = next(p for p in z.namelist() if p.endswith(suffix))
        rows = []
        for obj in ET.fromstring(z.read(path)).findall("object"):
            coords = [
                min(1, max(0, float(obj.findtext("bndbox/" + k)) / 200))
                for k in ["xmin", "ymin", "xmax", "ymax"]
            ]
            rows.append([LABELS.index(obj.findtext("name").strip()), *coords])
        return rows
