from unittest import TestCase
import csv, io
from PIL import Image
import numpy as np
from fastapi.testclient import TestClient
from app import app, ROOT, analyze
from model import LABELS

client = TestClient(app)


def sample():
    buf = io.BytesIO()
    Image.effect_noise((200, 200), 60).save(buf, "PNG")
    return buf.getvalue()


class Tests(TestCase):
    def test_bad_image(self):
        self.assertEqual(
            client.post(
                "/api/analyze", files={"file": ("a.jpg", b"broken")}
            ).status_code,
            422,
        )

    def test_predictions(self):
        out = client.post("/api/analyze", files={"file": ("a.png", sample())}).json()
        self.assertEqual(out["top"], int(np.argmax(out["scores"])))
        self.assertAlmostEqual(sum(out["scores"]), 1, places=5)
        self.assertTrue(out["cam"].startswith("data:image/png;base64,"))

    def test_repeatability(self):
        x = sample()
        self.assertEqual(analyze(x)["scores"], analyze(x)["scores"])

    def test_low_contrast(self):
        buf = io.BytesIO()
        Image.new("L", (64, 64), 100).save(buf, "PNG")
        self.assertTrue(analyze(buf.getvalue())["flat"])

    def test_split(self):
        with open(ROOT / "results/split.csv") as fp:
            rows = list(csv.DictReader(fp))
        self.assertEqual(len(set(r["sha256"] for r in rows)), 1799)
        for split, n in [("train", 1223), ("val", 216), ("test", 360)]:
            self.assertEqual(sum(r["split"] == split for r in rows), n)

    def test_reports(self):
        data = client.get("/api/results").json()
        self.assertEqual(len(data["models"]), 5)
        for d in data["models"].values():
            mat = np.array(d["matrix"])
            self.assertEqual(mat.shape, (6, 6))
            self.assertTrue((mat.sum(1) == 60).all())
            self.assertAlmostEqual(mat.trace() / 360, d["accuracy"])

    def test_paths(self):
        self.assertEqual(client.get("/api/sample/texture.pt").status_code, 404)

    def test_large(self):
        self.assertEqual(
            client.post(
                "/api/analyze", files={"file": ("bad.jpg", bytes(8000001))}
            ).status_code,
            413,
        )


class SecondVersion(TestCase):
    def test_inference(self):
        r = analyze(sample())
        self.assertIn(r["svm"], range(6))
        self.assertAlmostEqual(np.linalg.norm(r["embedding"]), 1, places=5)
        self.assertLessEqual(len(r["boxes"]), 20)

    def test_duplicate_suppression(self):
        import torch, grid

        b = torch.tensor([[0.0, 0.0, 1.0, 1.0]] * 3)
        logits = torch.tensor([[9.0, 0.0], [9.0, 0.0], [0.0, 9.0]])
        out = grid.boxes((b, torch.ones(3) * 8, logits))
        self.assertEqual(len(out), 2)

    def test_threshold(self):
        import grid, torch

        self.assertEqual(grid.boxes(grid.decode(torch.zeros(1, 44, 6, 6))), [])

    def test_overlap(self):
        import grid, torch

        a = torch.tensor([0.0, 0.0, 1.0, 1.0])
        self.assertAlmostEqual(grid.iou(a, a).item(), 1)
        self.assertEqual(grid.iou(a, a + 1).item(), 0)


class HealthTests(TestCase):
    def test_health(self):
        self.assertEqual(client.get("/health").json()["status"], "ok")

    def test_small_image(self):
        buf = io.BytesIO()
        Image.new("L", (16, 16)).save(buf, "PNG")
        self.assertEqual(client.post("/api/analyze", files={"file": ("small.png", buf.getvalue())}).status_code, 422)
