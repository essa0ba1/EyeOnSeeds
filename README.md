# SeedVision

**Maize seed germination and root detection**

SeedVision is a small computer-vision application for inspecting maize seed images. It detects seed stages and root structures, draws the predictions on the image, and estimates how many detected seeds have shown evidence of germination.

The app is built with Gradio and runs an MNN model locally. It is intended as a research prototype and demonstration tool, not as a replacement for a laboratory germination test.

## What it does

- Detects five classes: `ungerminated`, `germinating`, `germinated`, `primary root`, and `secondary root`.
- Shows the detections, confidence scores, and seed IDs on the uploaded image.
- Reports the number of detected seeds and the number interpreted as germinated.
- Associates nearby root detections with seed detections, so roots are treated as parts of a seed rather than additional seeds.
- Shows both a seed-level interpretation table and the raw five-class detection breakdown.
- Includes an examples gallery for trying representative images.
- Runs locally through MNN, with CPU as the default backend.

## How the germination estimate is calculated

The detector predicts three seed classes and two root-structure classes. Only the three seed classes contribute to the total seed count:

\[
N = N_{ungerminated} + N_{germinating} + N_{germinated}
\]

A detected seed is counted as germinated in the app when either:

1. the model classifies the seed as `germinating` or `germinated`; or
2. at least one primary- or secondary-root detection is associated with that seed.

The estimate is then:

\[
\text{Estimated germination rate} =
\frac{\text{unique seeds interpreted as germinated}}{\text{total detected seeds}} \times 100
\]

Each seed is counted once. For example, if three root boxes are associated with the same seed, they provide root evidence for one seed; they do not add three seeds to the denominator or numerator.

### Root-to-seed association

The current app uses a geometric matching rule. For each detected root box, it measures the gap between that box and each seed box, normalizes the gap by the seed-box diagonal, and assigns the root to the closest eligible seed when the normalized gap is within the selected tolerance. The default tolerance is `0.75`.

This is a practical heuristic, not a learned root-to-seed identity model. It can make incorrect matches when seeds are close together, roots cross, or boxes are imprecise. Review the annotated image and the seed-level table before relying on the estimate.

The app currently treats an associated primary-root **or** secondary-root detection as evidence of germination. If the project requires a stricter radicle-emergence rule, that criterion should be reviewed and validated against the intended scoring protocol.

## Model and validation results

The Gradio app loads an MNN model from `models/best3.mnn` by default. The validation report supplied for this project is shown below.

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|---:|---:|
| **All** | 2,719 | 27,190 | **0.924** | **0.952** | **0.958** | **0.845** |
| Ungerminated | 2,719 | 22,619 | 0.998 | 0.999 | 0.990 | 0.882 |
| Germinating | 857 | 1,036 | 0.930 | 0.955 | 0.966 | 0.827 |
| Germinated | 229 | 248 | 0.788 | 0.871 | 0.878 | 0.733 |
| Primary root | 538 | 726 | 0.914 | 0.950 | 0.968 | 0.863 |
| Secondary root | 1,174 | 2,561 | 0.990 | 0.986 | 0.989 | Not included in the supplied log |

These are validation results for the reported dataset split. They should not be read as evidence that the model will achieve the same performance on images from a different camera, background, lighting setup, seed batch, or acquisition environment. Tests on images outside the original data domain showed that generalization remains an area for improvement.

The `best3.mnn` file should be exported from the same trained checkpoint represented by this validation report. If it was exported from a different checkpoint, update this section with the correct metrics.

## Project layout

The app expects a directory structure like this:

```text
SeedVision/
├── seedvision_gradio.py
├── README.md
├── models/
│   └── best3.mnn
└── examples/
    ├── 01_original_domain.jpg
    ├── 02_original_domain.jpg
    ├── 03_original_domain.jpg
    ├── 04_domain_shift.jpg
    └── 05_domain_shift.jpg
```

The examples directory is optional, but at least five images are needed to show the gallery. A useful demonstration set contains a few images from the original data domain and a few images from different backgrounds or acquisition conditions. The app searches for up to 20 supported images, including images in subfolders. Supported extensions are JPG, JPEG, PNG, BMP, WEBP, TIF, and TIFF.

To use a different examples directory, set `SEEDVISION_EXAMPLES_DIR` before launching the app.

## Requirements

- Python 3.10 or a compatible Python version supported by your MNN installation.
- MNN Python bindings, including `MNN`, `MNN.cv`, and `MNN.numpy`.
- Gradio.
- Pillow.

The MNN Python package is platform- and Python-build-dependent. Install a build that matches your system and Python interpreter, following the MNN installation instructions for your platform. Then install the other Python dependencies:

```bash
python3 -m pip install --upgrade pip
python3 -m pip install gradio pillow
```

You can check that the required modules are importable with:

```bash
python3 - <<'PY'
import MNN
import MNN.cv
import MNN.numpy
import gradio
from PIL import Image

print("MNN, Gradio, and Pillow imports are OK")
PY
```

## Run the application

From the project directory, make sure the model is available at `models/best3.mnn`, then run:

```bash
python3 seedvision_gradio.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860) in your browser.

The app listens on port `7860`. It binds to `0.0.0.0`, which can make it reachable from other devices on the same network depending on your firewall and network configuration. It does not include user authentication. Do not expose it directly to the public internet without adding appropriate access controls.

## Using the app

1. Upload an image, or choose one from the examples gallery.
2. Select **Analyze image**.
3. Inspect the annotated image. Seed boxes are labelled with a seed ID and the final interpretation. Root boxes show their predicted class and, when matched, the seed ID they were assigned to.
4. Review the summary metrics and the seed-level interpretation table.
5. Use the raw detection table when you want to inspect the model's original five-class predictions separately from the seed-level interpretation.

The advanced settings are collapsed by default. Their initial values are:

| Setting | Default |
|---|---:|
| Input size | 1024 × 1024 |
| Confidence threshold | 0.40 |
| NMS IoU threshold | 0.30 |
| Maximum detections | 200 |
| MNN backend | CPU |
| Precision | normal |
| CPU threads | 4 |
| Test-time augmentation | none |
| Root-to-seed association tolerance | 0.75 |
| Letterbox preprocessing | Off |

When letterbox is off, the image is resized directly to 1024 × 1024, which changes its aspect ratio. When it is on, the app pads the bottom and/or right side to make a square before resizing. Use the preprocessing option that matches the one used when the model was trained/exported.

Test-time augmentation (TTA) can run extra flipped or colour-adjusted views of the image. It may change predictions and increases inference time, so the default is `none`. Treat TTA as an inference option to evaluate, not as a guaranteed accuracy improvement.

## Known limitations

- The germination percentage depends on the seeds detected by the model. Missed or duplicated seed boxes affect both the numerator and denominator.
- Root-to-seed matching is based on bounding-box distance. Crowded images and overlapping roots can cause incorrect associations.
- The current rule accepts either a primary-root or a secondary-root association as root evidence. This should be checked against the biological scoring protocol used for the intended application.
- The validation metrics describe the supplied validation split. They do not establish performance on new environments.
- The application reports an image-based estimate. It does not assess every criterion used in a formal seed-lot or normal-seedling germination test.
- Changing the confidence threshold, NMS threshold, preprocessing, backend, or TTA setting can change the number of detections and the estimated rate.

## Notes before sharing the project

Before publishing the repository, add the source dataset citation and check the terms that apply to the dataset, trained weights, and MNN export. The code, model weights, and training data may have different licensing conditions. Do not commit private datasets, API keys, credentials, or files you do not have permission to redistribute.

---

SeedVision is a proof of concept for image-based maize seed and root analysis. Its purpose is to make the model's predictions easier to inspect, including cases where the model does not generalize well.
