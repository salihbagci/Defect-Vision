# DefectVision 2.0 | Steel surface inspection
A six-class computer vision experiment and local Turkish / English inspection dashboard. The included PyTorch CNN and HOG-SVM run on every image. Three further models appear in the offline benchmark. **Every input is forced into a defect class.** Clean steel and unrelated images are out of scope.

![Benchmark dashboard](preview.png)

## Local demo · Python 3.12
~~~bash
python -m pip install -r requirements.txt
python -m uvicorn app:app --port 8200
~~~
Open http://127.0.0.1:8200 and /docs for the API. Choose up to 20 images (8 MB each). Inference is local. CSV rows stay in the current tab. Browser storage holds daily aggregate counters and the language preference. Grad-CAM uses the predicted logit and the last pooled 6 × 6 features. A heatmap indicates positive evidence, not a segmentation or a bounding box. Raw softmax scores are uncalibrated.

## Try the workflow

1. Download the optional test set from the inspection tab. Select a sample and compare the full-image TextureNet label with the HOG-SVM vote. Agreement is not proof of correctness.
2. Green rectangles are model predictions. Toggle the dashed yellow XML annotations on a downloaded example. Labels are fetched separately after inference. The second pane displays Grad-CAM.
3. Camera mode on localhost needs browser permission. Choose a single center crop or sample every three seconds. Busy frames are skipped. Close the camera to release it. A laptop webcam differs from the original inspection sensor.
4. To try reference screening, upload 5–30 distinct known-clean images of the same material, lighting and magnification. Use separate images for inspection. Reloading or changing languages clears the session and reference bank. Export CSV before switching. Use Print → Save as PDF for a selected inspection.
5. Daily counts reflect predictions, including repeated views of the same part. Clear a date to delete its counters. Do not interpret counts as verified defect rates.

## Localization and reference screening

The experimental detector is a custom YOLO-style head on frozen TextureNet features. It uses a 6×6 grid with four anchors per cell, no external YOLO checkpoint. Training targets come from XML files matched by unique filename across both directories. Center-cell collisions use the next available anchor. Each image retains up to 20 predictions after a 0.30 score threshold and class-wise nonmaximum suppression at 0.40 IoU. CSV boxes use [score, zero-based class, left, top, right, bottom] in normalized image coordinates.

The reference bank uses unit-normalized 64-dimensional pooled features. Its threshold is the nearest-rank 95th percentile of leave-one-out nearest-neighbor cosine distances. Queries beyond it are flagged. The benchmark lacks clean steel, so this heuristic has no measured clean-vs-defective performance. Always validate with independent parts. An empty detection does not establish a clean surface.

## Data and license
[NEU Surface Defect Database, Kaggle mirror by Kaustubh Dixit](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database). The mirror has unknown license metadata. No source photographs are distributed in this project. Check usage rights before downloading or reusing. The optional download button fetches the 26.4 MiB zip directly from Kaggle and verifies SHA-256. If access fails, download the same archive manually to data/neu.zip. Then run python samples.py and reload. All test labels are visible in filenames for teaching. The classifier receives pixel values only.

## Reproduce from the project root
Use a separate Python 3.12 environment. Training replaces the checkpoint and reports. Stop the web process first.
~~~bash
python -m pip install -r training.txt
python samples.py
python train.py data/neu.zip
python compare.py data/neu.zip
python baseline.py
python fit_grid.py
python audit.py data/neu.zip
python sensitivity.py
python verify.py data/neu.zip
python -m unittest -v
~~~
The two frozen backbones download standard weights via torchvision. CPU training, seed 42. Cross-platform arithmetic can shift borderline predictions. The full test check verifies manifest hashes and replays the saved TextureNet predictions. To run the API in a container, build with docker build -t defectvision . and use docker run --rm -p 127.0.0.1:8200:8000 defectvision.

## Study design
Use the archive's validation folder as the final holdout (360). Deduplicate decoded grayscale pixels and split the remaining 1,439 training images into 1,223 train and 216 validation images using stratification. results/split.csv carries paths, hashes, labels and membership. Label IDs in order: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches. Labels come from folders. Detection annotations are not used.

- HOG descriptors: 9 bins, 12-pixel cells and 2×2-cell blocks, with an RBF SVM or 150-tree random forest.
- MobileNetV3 Small and ResNet18: frozen ImageNet features on 96×96 grayscale images broadcast to RGB, ImageNet normalization, standardized logistic regression. C selected by validation accuracy.
- TextureNet: per-image standardization, random batch flips, four convolution blocks, global pooling, dropout, AdamW, cosine decay. Best validation accuracy checkpoint, patience seven.
- Audit: normalized thumbnail correlation at 32×32. Nine test images meet the 0.98 similarity threshold against train or validation. results/metrics.csv includes a secondary sensitivity check without those nine. Similarity is a screening heuristic. No coil-level or independent factory validation is available.

## Results

| Model | Correct | Accuracy | Macro F1 |
|---|---:|---:|---:|
| TextureNet | 350/360 | 97.22% | 97.17% |
| ResNet18 | 347/360 | 96.39% | 96.36% |
| MobileNetV3 Small | 331/360 | 91.94% | 91.67% |
| HOG-SVM | 315/360 | 87.50% | 87.33% |
| HOG-RF | 268/360 | 74.44% | 73.92% |

All ten TextureNet errors occurred on inclusion images. Eight were predicted as pitted surface. See the [Turkish project report](DefectVision-2.0-Rapor.pdf) for the confusion matrix and limitations.

### Box detection on the same 360 images

Checkpoint selected by validation F1 at epoch 32 of 40. Greedy one-to-one matching with the same class and IoU ≥ 0.50 yielded **306 matched boxes** across 622 predictions and 854 annotations. Precision 49.20%, recall 35.83%, F1 41.46%. The detector misses many defects. These are fixed-threshold metrics, separate from image accuracy.

## API reliability
`GET /health` reports API liveness after model initialization. Tests cover invalid and undersized images, upload size, prediction shape, checkpoint repeatability and historical evaluation consistency. A healthy endpoint does not certify inspection accuracy. Existing model weights and benchmark reports are unchanged.
