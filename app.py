import MNN
import MNN.cv as cv2
import MNN.numpy as np
import gradio as gr

from pathlib import Path
from math import hypot
import os
from PIL import Image, ImageDraw, ImageFont


# --------------------------------------------------
# Configuration
# --------------------------------------------------

LABELS = [
    "ungerminated",
    "germinating",
    "germinated",
    "primary root",
    "secondary root",
]

INPUT_SIZE = 1024
DEFAULT_CONF_THRESHOLD = 0.4
DEFAULT_IOU_THRESHOLD = 0.3
DEFAULT_MAX_DETECTIONS = 200

# Put at least five curated JPG/PNG images in this folder. You can override
# the location with SEEDVISION_EXAMPLES_DIR without changing the script.
PROJECT_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = Path(
    os.environ.get("SEEDVISION_EXAMPLES_DIR", str(PROJECT_DIR / "examples"))
).expanduser()
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MIN_EXAMPLE_IMAGES = 5
MAX_EXAMPLE_IMAGES = 20


def discover_example_images():
    """Find curated demo images under EXAMPLES_DIR (including subfolders)."""
    if not EXAMPLES_DIR.is_dir():
        return []

    images = [
        path for path in EXAMPLES_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    return sorted(images, key=lambda path: str(path).lower())[:MAX_EXAMPLE_IMAGES]


# Pillow expects RGB tuples.
COLORS = [
    (255, 80, 80),
    (255, 165, 0),
    (0, 200, 100),
    (50, 150, 255),
    (180, 100, 255),
]


def load_annotation_font(image_width, image_height):
    """Load a readable bold font scaled to the output image dimensions."""
    font_size = max(14, min(30, round(max(image_width, image_height) * 0.022)))
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
    ]

    for font_path in font_candidates:
        try:
            return ImageFont.truetype(font_path, size=font_size)
        except (OSError, TypeError):
            continue

    # Newer Pillow versions accept a size for load_default; older versions do not.
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def draw_detection_label(draw, box, label, color, font, image_size):
    """Draw a padded, high-contrast label that stays inside the image."""
    x0, y0, x1, y1 = box
    image_width, image_height = image_size
    font_size = getattr(font, "size", 16)
    padding = max(4, round(font_size * 0.22))

    # Measure text independently of its eventual position.
    measured = draw.textbbox((0, 0), label, font=font)
    text_width = measured[2] - measured[0]
    text_height = measured[3] - measured[1]
    label_width = text_width + 2 * padding
    label_height = text_height + 2 * padding

    # Keep the label horizontally inside the image, including near the right edge.
    label_x = min(max(0, x0), max(0, image_width - label_width))

    # Prefer above the box; put it just inside the box when there is no room above.
    label_y = y0 - label_height
    if label_y < 0:
        label_y = min(y0, max(0, image_height - label_height))

    label_right = min(image_width - 1, label_x + label_width)
    label_bottom = min(image_height - 1, label_y + label_height)
    draw.rectangle(
        [label_x, label_y, label_right, label_bottom],
        fill=color,
        outline=(255, 255, 255),
        width=max(1, round(font_size * 0.06)),
    )
    # Adjust for the font's internal top/left bearing so the text is centered in the pad.
    draw.text(
        (label_x + padding - measured[0], label_y + padding - measured[1]),
        label,
        fill=(255, 255, 255),
        font=font,
        stroke_width=max(1, round(font_size * 0.035)),
        stroke_fill=(0, 0, 0),
    )


# --------------------------------------------------
# HSV augmentation
# --------------------------------------------------

def hsv_augment(image, hue_shift=4.0, saturation_gain=1.15, value_gain=1.10):
    """Apply deterministic HSV variation to an MNN BGR image."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    h = np.mod(h.astype(np.float32) + hue_shift, 180.0)
    s = np.clip(s.astype(np.float32) * saturation_gain, 0, 255)
    v = np.clip(v.astype(np.float32) * value_gain, 0, 255)

    hsv_aug = cv2.merge([
        h.astype(np.uint8),
        s.astype(np.uint8),
        v.astype(np.uint8),
    ])

    return cv2.cvtColor(hsv_aug, cv2.COLOR_HSV2BGR)


# --------------------------------------------------
# Preprocessing: optional letterbox / direct resize
# --------------------------------------------------

def preprocess(image, use_letterbox=False):
    """
    Prepare a BGR image for the model.

    use_letterbox=False:
        Directly stretch the full image to INPUT_SIZE x INPUT_SIZE.
        Aspect ratio is NOT preserved.

    use_letterbox=True:
        Preserve aspect ratio by padding the image to a square first.
        Padding is added to the bottom and/or right, matching the
        top-left-aligned padding used in the original MNN script.

    Returns:
        input_var: MNN tensor in NC4HW4 layout
        scale_x:   original-image pixels per model-input pixel (x)
        scale_y:   original-image pixels per model-input pixel (y)
        iw:        original width
        ih:        original height
    """
    ih, iw, channels = image.shape
    if channels != 3:
        raise ValueError(f"Expected a 3-channel BGR image, got shape {image.shape}")

    if use_letterbox:
        # Preserve aspect ratio: pad bottom/right to make a square.
        length = max(ih, iw)
        padded = np.pad(
            image,
            [
                [0, length - ih],
                [0, length - iw],
                [0, 0],
            ],
            "constant",
        )

        resized = cv2.resize(
            padded,
            (INPUT_SIZE, INPUT_SIZE),
            0.0,
            0.0,
            cv2.INTER_CUBIC,
            -1,
            [0.0, 0.0, 0.0],
            [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0],
        )

        # Since padding is added only at bottom/right, no offset
        # needs to be subtracted from the predicted coordinates.
        scale_x = length / INPUT_SIZE
        scale_y = length / INPUT_SIZE

    else:
        # Direct resize: stretch the entire image to a square.
        resized = cv2.resize(
            image,
            (INPUT_SIZE, INPUT_SIZE),
            0.0,
            0.0,
            cv2.INTER_CUBIC,
            -1,
            [0.0, 0.0, 0.0],
            [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0],
        )

        scale_x = iw / INPUT_SIZE
        scale_y = ih / INPUT_SIZE

    # BGR -> RGB
    resized = resized[..., ::-1]

    # NHWC -> NC4HW4
    input_var = np.expand_dims(resized, 0)
    input_var = MNN.expr.convert(input_var, MNN.expr.NC4HW4)

    return input_var, scale_x, scale_y, iw, ih


# --------------------------------------------------
# Inference for one view
# --------------------------------------------------

def predict_view(net, image, flip_code=None, use_letterbox=False):
    """
    Run one inference pass.

    flip_code:
        None = original
        1    = horizontal flip
        0    = vertical flip
       -1    = horizontal + vertical flip

    Returned boxes are in the coordinate system of the unflipped
    input image, in original-image pixels.
    """
    ih, iw, _ = image.shape

    # Flip before resizing. The image dimensions remain iw x ih.
    view = cv2.flip(image, flip_code) if flip_code is not None else image

    input_var, scale_x, scale_y, _, _ = preprocess(view, use_letterbox=use_letterbox)

    output_var = net.forward(input_var)
    output_var = MNN.expr.convert(output_var, MNN.expr.NCHW)
    output_var = output_var.squeeze()

    # This script preserves your model's existing output assumption:
    # [4 + number_of_classes, number_of_predictions].
    expected_channels = 4 + len(LABELS)
    if len(output_var.shape) != 2 or output_var.shape[0] != expected_channels:
        raise RuntimeError(
            f"Unexpected model output shape: {output_var.shape}. "
            f"Expected [{expected_channels}, N]. Check the MNN export/output format."
        )

    cx = output_var[0]
    cy = output_var[1]
    w = output_var[2]
    h = output_var[3]
    probs = output_var[4:]

    # Center xywh -> corner xyxy, still in 1024x1024 model coordinates.
    x0 = (cx - w * 0.5) * scale_x
    y0 = (cy - h * 0.5) * scale_y
    x1 = (cx + w * 0.5) * scale_x
    y1 = (cy + h * 0.5) * scale_y

    # Reverse the flip using ORIGINAL image dimensions.
    if flip_code in (1, -1):
        old_x0 = x0
        x0 = iw - x1
        x1 = iw - old_x0

    if flip_code in (0, -1):
        old_y0 = y0
        y0 = ih - y1
        y1 = ih - old_y0

    boxes = np.stack([x0, y0, x1, y1], axis=1)
    scores = np.max(probs, axis=0)
    class_ids = np.argmax(probs, axis=0)

    return boxes, scores, class_ids


# --------------------------------------------------
# Build TTA views
# --------------------------------------------------

def build_views(original_image, tta, hue_shift, saturation_gain, value_gain, mixup_alpha):
    views = [("original", original_image, None)]

    # Geometric TTA
    if tta in ("hflip", "flips", "all"):
        views.append(("horizontal", original_image, 1))

    if tta in ("flips", "all"):
        views.extend([
            ("vertical", original_image, 0),
            ("horizontal_vertical", original_image, -1),
        ])

    # Color TTA
    if tta in ("color", "all"):
        hsv_image = hsv_augment(
            original_image,
            hue_shift=hue_shift,
            saturation_gain=saturation_gain,
            value_gain=value_gain,
        )

        # Blend original image with its HSV-augmented version.
        mixup_image = cv2.addWeighted(
            original_image,
            1.0 - mixup_alpha,
            hsv_image,
            mixup_alpha,
            0,
        )

        views.extend([
            ("hsv", hsv_image, None),
            ("mixup", mixup_image, None),
        ])

    return views


# --------------------------------------------------
# MNN scalar helper
# --------------------------------------------------

def read_scalar(var):
    """Read a scalar from an MNN Expr Var."""
    if hasattr(var, "read_as_tuple"):
        value = var.read_as_tuple()
        if isinstance(value, (tuple, list)):
            return float(value[0])
        return float(value)

    value = var.read() if hasattr(var, "read") else var
    if hasattr(value, "item"):
        return float(value.item())
    if isinstance(value, (tuple, list)):
        return float(value[0])
    return float(value)


# --------------------------------------------------
# Root-to-seed association and germination metrics
# --------------------------------------------------

SEED_LABELS = ("ungerminated", "germinating", "germinated")
ROOT_LABELS = ("primary root", "secondary root")
INITIATED_SEED_LABELS = ("germinating", "germinated")

# A root is associated with a seed when the minimum distance between their
# bounding boxes is no greater than this fraction of the seed-box diagonal.
# Tune this in the UI if roots are consistently missed or assigned incorrectly.
DEFAULT_ROOT_ASSOCIATION_GAP_RATIO = 0.75


def box_gap_and_center_distance(box_a, box_b):
    """Return rectangle gap and center distance in pixels for xyxy boxes."""
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b

    gap_x = max(0.0, bx0 - ax1, ax0 - bx1)
    gap_y = max(0.0, by0 - ay1, ay0 - by1)
    gap = hypot(gap_x, gap_y)

    acx, acy = (ax0 + ax1) * 0.5, (ay0 + ay1) * 0.5
    bcx, bcy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
    center_distance = hypot(acx - bcx, acy - bcy)
    return gap, center_distance


def associate_roots_to_seeds(detections, max_gap_ratio=DEFAULT_ROOT_ASSOCIATION_GAP_RATIO):
    """Associate each detected root with at most one nearby seed detection.

    The root may overlap the seed box or be close to it. For each root, the
    closest eligible seed is selected. Multiple root detections may map to the
    same seed, but that seed is counted only once for germination percentage.

    Returns:
        root_to_seed: {root_detection_index: seed_detection_index}
    """
    seed_indices = [
        i for i, det in enumerate(detections)
        if det["class_name"] in SEED_LABELS
    ]
    root_indices = [
        i for i, det in enumerate(detections)
        if det["class_name"] in ROOT_LABELS
    ]

    root_to_seed = {}
    for root_idx in root_indices:
        root_box = detections[root_idx]["box"]
        candidates = []

        for seed_idx in seed_indices:
            seed_box = detections[seed_idx]["box"]
            sx0, sy0, sx1, sy1 = seed_box
            seed_diagonal = max(hypot(sx1 - sx0, sy1 - sy0), 1.0)
            gap, center_distance = box_gap_and_center_distance(root_box, seed_box)
            normalized_gap = gap / seed_diagonal

            if normalized_gap <= float(max_gap_ratio):
                # Prefer the smallest box-to-box gap; use center distance to
                # break ties when the root overlaps more than one seed box.
                candidates.append((normalized_gap, center_distance / seed_diagonal, seed_idx))

        if candidates:
            candidates.sort(key=lambda item: (item[0], item[1]))
            root_to_seed[root_idx] = candidates[0][2]

    return root_to_seed


def calculate_germination_metrics(detections, root_to_seed):
    """Fuse seed-stage predictions and associated root detections at seed level.

    A seed is counted as germinated when either:
      1. its seed detection is classified as ``germinating`` or ``germinated``, or
      2. one or more primary/secondary-root detections are associated with it.

    Roots are evidence about a seed; they are never added to the seed denominator.
    Multiple root boxes associated with one seed still contribute one germinated seed.
    """
    seed_indices = {
        i for i, det in enumerate(detections)
        if det["class_name"] in SEED_LABELS
    }
    model_positive_indices = {
        i for i, det in enumerate(detections)
        if det["class_name"] in INITIATED_SEED_LABELS
    } & seed_indices
    root_confirmed_indices = set(root_to_seed.values()) & seed_indices

    germinated_indices = model_positive_indices | root_confirmed_indices
    overlap_indices = model_positive_indices & root_confirmed_indices

    total_seeds = len(seed_indices)
    germinated_count = len(germinated_indices)
    root_detection_count = sum(
        1 for det in detections if det["class_name"] in ROOT_LABELS
    )
    associated_root_count = len(root_to_seed)

    germination_pct = (
        100.0 * germinated_count / total_seeds if total_seeds else None
    )

    return {
        "total_seeds": total_seeds,
        "germinated_seed_count": germinated_count,
        "germination_pct": germination_pct,
        "root_detections": root_detection_count,
        "associated_root_detections": associated_root_count,
        "unassociated_root_detections": root_detection_count - associated_root_count,
        "root_confirmed_seed_count": len(root_confirmed_indices),
        "model_positive_seed_count": len(model_positive_indices),
        "model_and_root_overlap_count": len(overlap_indices),
    }


def build_seed_level_interpretation(detections, root_to_seed, seed_display_ids):
    """Build one final interpretation row per seed detection.

    Returns:
        rows: rows for the Gradio seed-level Dataframe
        status_by_seed: final status/evidence text keyed by seed detection index
        root_counts_by_seed: primary/secondary root-box counts keyed by seed index
    """
    root_counts_by_seed = {}
    for root_idx, seed_idx in root_to_seed.items():
        root_class = detections[root_idx]["class_name"]
        counts = root_counts_by_seed.setdefault(
            seed_idx, {"primary root": 0, "secondary root": 0}
        )
        counts[root_class] += 1

    rows = []
    status_by_seed = {}
    seed_indices = [
        i for i, det in enumerate(detections)
        if det["class_name"] in SEED_LABELS
    ]

    for seed_idx in seed_indices:
        det = detections[seed_idx]
        model_class = det["class_name"]
        root_counts = root_counts_by_seed.get(
            seed_idx, {"primary root": 0, "secondary root": 0}
        )
        primary_count = root_counts["primary root"]
        secondary_count = root_counts["secondary root"]
        has_root = (primary_count + secondary_count) > 0
        model_positive = model_class in INITIATED_SEED_LABELS

        if model_positive and has_root:
            final_status = "Germinated"
            evidence = "Model stage + root detection"
            short_evidence = "model+root"
        elif has_root:
            final_status = "Germinated"
            evidence = "Associated root detection"
            short_evidence = "root"
        elif model_positive:
            final_status = "Germinated"
            evidence = "Model stage prediction"
            short_evidence = "model"
        else:
            final_status = "Ungerminated"
            evidence = "No positive stage/root evidence"
            short_evidence = "none"

        status_by_seed[seed_idx] = {
            "final_status": final_status,
            "evidence": evidence,
            "short_evidence": short_evidence,
            "primary_roots": primary_count,
            "secondary_roots": secondary_count,
        }
        rows.append([
            f"S{seed_display_ids[seed_idx]}",
            model_class,
            primary_count,
            secondary_count,
            evidence,
            final_status,
        ])

    return rows, status_by_seed, root_counts_by_seed


# --------------------------------------------------
# Main prediction function used by Gradio
# --------------------------------------------------

def run_inference(
    image_path,
    model_path,
    precision,
    backend,
    thread,
    tta,
    conf_threshold,
    iou_threshold,
    hue_shift,
    saturation_gain,
    value_gain,
    mixup_alpha,
    root_association_gap_ratio,
    use_letterbox,
):
    if not image_path:
        raise gr.Error("Please upload an image.")

    model_file = Path(model_path).expanduser()
    if not model_file.is_file():
        raise gr.Error(f"MNN model file not found: {model_file}")

    # Configure MNN runtime and load the model for this request.
    config = {
        "precision": precision,
        "backend": backend,
        "numThread": int(thread),
    }
    try:
        runtime_manager = MNN.nn.create_runtime_manager((config,))
        net = MNN.nn.load_module_from_file(
            str(model_file),
            [],
            [],
            runtime_manager=runtime_manager,
        )
    except Exception as exc:
        raise gr.Error(f"Could not load the MNN model: {exc}") from exc

    original_image = cv2.imread(str(image_path))
    if original_image is None:
        raise gr.Error(f"Could not read uploaded image: {image_path}")

    ih, iw, channels = original_image.shape
    if channels != 3:
        raise gr.Error(f"Expected a 3-channel image, got shape {original_image.shape}")

    views = build_views(
        original_image,
        tta,
        float(hue_shift),
        float(saturation_gain),
        float(value_gain),
        float(mixup_alpha),
    )

    all_boxes = []
    all_scores = []
    all_class_ids = []

    try:
        for view_name, view_image, flip_code in views:
            print(f"Running inference: {view_name}")
            boxes, scores, class_ids = predict_view(
                net,
                view_image,
                flip_code,
                use_letterbox=bool(use_letterbox),
            )
            all_boxes.append(boxes)
            all_scores.append(scores)
            all_class_ids.append(class_ids)

        all_boxes = np.concatenate(all_boxes, axis=0)
        all_scores = np.concatenate(all_scores, axis=0)
        all_class_ids = np.concatenate(all_class_ids, axis=0)

        # Clip predictions to the original image boundaries.
        x0 = np.clip(all_boxes[:, 0], 0, iw)
        y0 = np.clip(all_boxes[:, 1], 0, ih)
        x1 = np.clip(all_boxes[:, 2], 0, iw)
        y1 = np.clip(all_boxes[:, 3], 0, ih)
        all_boxes = np.stack([x0, y0, x1, y1], axis=1)

        # Class-aware NMS using a coordinate offset per class.
        class_offset = float(max(iw, ih) + 1)
        offsets = all_class_ids.astype(np.float32) * class_offset
        nms_boxes = np.stack([
            all_boxes[:, 0] + offsets,
            all_boxes[:, 1] + offsets,
            all_boxes[:, 2] + offsets,
            all_boxes[:, 3] + offsets,
        ], axis=1)

        result_ids = MNN.expr.nms(
            nms_boxes,
            all_scores,
            DEFAULT_MAX_DETECTIONS,
            float(iou_threshold),
            float(conf_threshold),
        )

        result_boxes = all_boxes[result_ids]
        result_scores = all_scores[result_ids]
        result_class_ids = all_class_ids[result_ids]

        # MNN imread returns BGR; Pillow expects RGB.
        raw_image = original_image.read()
        annotated = Image.fromarray(raw_image[..., ::-1].copy()).convert("RGB")
        draw = ImageDraw.Draw(annotated)
        font = load_annotation_font(iw, ih)
        font_size = getattr(font, "size", 16)
        box_line_width = max(3, round(font_size * 0.14))

        counts = {label: 0 for label in LABELS}
        scores_by_class = {label: [] for label in LABELS}
        detections = []

        # Convert MNN outputs to ordinary Python values before performing
        # association and drawing. Each detection is kept as one object.
        for i in range(len(result_boxes)):
            box_values = result_boxes[i].read_as_tuple()
            x0, y0, x1, y1 = [float(v) for v in box_values]
            score = read_scalar(result_scores[i])
            class_id = int(read_scalar(result_class_ids[i]))

            if class_id < 0 or class_id >= len(LABELS):
                continue
            if x1 <= x0 or y1 <= y0:
                continue

            x0 = max(0, min(iw, int(round(x0))))
            y0 = max(0, min(ih, int(round(y0))))
            x1 = max(0, min(iw, int(round(x1))))
            y1 = max(0, min(ih, int(round(y1))))
            if x1 <= x0 or y1 <= y0:
                continue

            class_name = LABELS[class_id]
            detections.append({
                "box": (x0, y0, x1, y1),
                "score": float(score),
                "class_id": class_id,
                "class_name": class_name,
            })
            counts[class_name] += 1
            scores_by_class[class_name].append(float(score))

        # Associate root detections to seed detections. A root is evidence about
        # a seed, not an additional seed object.
        root_to_seed = associate_roots_to_seeds(
            detections,
            max_gap_ratio=float(root_association_gap_ratio),
        )
        seed_detection_indices = [
            i for i, det in enumerate(detections)
            if det["class_name"] in SEED_LABELS
        ]
        seed_display_ids = {
            det_idx: seed_number
            for seed_number, det_idx in enumerate(seed_detection_indices, start=1)
        }
        seed_table_rows, seed_status_by_index, root_counts_by_seed = (
            build_seed_level_interpretation(detections, root_to_seed, seed_display_ids)
        )

        root_mapping_parts = []
        for seed_idx in sorted(root_counts_by_seed, key=lambda idx: seed_display_ids[idx]):
            root_counts = root_counts_by_seed[seed_idx]
            root_mapping_parts.append(
                f"S{seed_display_ids[seed_idx]}: "
                f"primary={root_counts['primary root']}, "
                f"secondary={root_counts['secondary root']}"
            )
        root_mapping_summary = (
            "; ".join(root_mapping_parts)
            if root_mapping_parts else "No root boxes linked to seeds"
        )

        # Annotate each seed with the final seed-level interpretation, while
        # retaining the raw class in the seed-level table below.
        for det_idx, det in enumerate(detections):
            x0, y0, x1, y1 = det["box"]
            class_name = det["class_name"]
            score = det["score"]
            color = COLORS[det["class_id"]]

            if class_name in SEED_LABELS:
                seed_id = seed_display_ids[det_idx]
                interpretation = seed_status_by_index[det_idx]
                label = (
                    f"S{seed_id} {interpretation['final_status'].upper()} "
                    f"[{interpretation['short_evidence']}]"
                )
            else:
                label = f"{class_name}: {score:.2f}"
                associated_seed_idx = root_to_seed.get(det_idx)
                if associated_seed_idx is not None:
                    label += f" -> S{seed_display_ids[associated_seed_idx]}"

            draw.rectangle(
                [x0, y0, x1, y1],
                outline=color,
                width=box_line_width,
            )
            draw_detection_label(
                draw,
                (x0, y0, x1, y1),
                label,
                color,
                font,
                (iw, ih),
            )

    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Inference failed: {type(exc).__name__}: {exc}") from exc

    metrics = calculate_germination_metrics(detections, root_to_seed)

    # Raw model detections by class. Root classes are anatomical structures,
    # so their share of seed detections is intentionally shown as a dash.
    class_table_rows = []
    for class_name in LABELS:
        class_scores = scores_by_class[class_name]
        mean_confidence = (
            sum(class_scores) / len(class_scores) if class_scores else None
        )
        if class_name in SEED_LABELS and metrics["total_seeds"] > 0:
            seed_share_text = f"{100.0 * counts[class_name] / metrics['total_seeds']:.1f}%"
        else:
            seed_share_text = "—"

        class_table_rows.append([
            class_name,
            counts[class_name],
            round(mean_confidence, 3) if mean_confidence is not None else None,
            seed_share_text,
        ])

    if metrics["total_seeds"] == 0:
        summary = (
            f"Image: {iw} × {ih} pixels | TTA: {tta} | "
            f"Inference views: {len(views)} | Total detections: {sum(counts.values())}\n\n"
            "No seed detections were found above the confidence threshold. "
            "A germination percentage cannot be calculated without detected seeds.\n\n"
            f"Root boxes: {metrics['root_detections']} | "
            f"Associated with a seed: {metrics['associated_root_detections']} | "
            f"Unassociated: {metrics['unassociated_root_detections']}"
        )
        germination_pct = None
    else:
        germination_pct = metrics["germination_pct"]
        summary = (
            f"IMAGE SUMMARY\n"
            f"Detected seeds: {metrics['total_seeds']} "
            f"(model classes: ungerminated={counts['ungerminated']}, "
            f"germinating={counts['germinating']}, germinated={counts['germinated']})\n\n"
            f"ESTIMATED GERMINATION\n"
            f"{germination_pct:.1f}% "
            f"({metrics['germinated_seed_count']}/{metrics['total_seeds']} unique seeds)\n"
            f"Model predicted germinating/germinated: "
            f"{metrics['model_positive_seed_count']} seed(s)\n"
            f"Seeds with at least one associated root: "
            f"{metrics['root_confirmed_seed_count']} seed(s)\n"
            f"Seeds with both model-positive and root evidence: "
            f"{metrics['model_and_root_overlap_count']} seed(s)\n"
            "A seed is counted once if either the model stage is germinating/germinated "
            "or one or more root boxes are associated with it.\n\n"
            f"ROOT ASSOCIATION\n"
            f"Root boxes detected: {metrics['root_detections']} | "
            f"Linked to a seed: {metrics['associated_root_detections']} | "
            f"Unlinked: {metrics['unassociated_root_detections']}\n"
            f"Root boxes by seed: {root_mapping_summary}\n\n"
            "Read the Seed-level interpretation table for every seed's raw model class, "
            "root evidence, and final status. Root boxes are not extra seeds: multiple "
            "root boxes linked to the same seed still count as one germinated seed. "
            "Root-to-seed matching is geometric and should be visually checked in the annotation."
        )

    # Keep runtime/module references alive until inference is complete.
    _ = runtime_manager, net
    return (
        annotated,
        metrics["total_seeds"],
        metrics["germinated_seed_count"],
        germination_pct,
        metrics["root_detections"],
        metrics["root_confirmed_seed_count"],
        class_table_rows,
        seed_table_rows,
        summary,
    )


# --------------------------------------------------
# Gradio interface
# --------------------------------------------------

def build_gradio_app():
    with gr.Blocks(title="SeedVision | Maize Germination Analysis") as demo:
        gr.Markdown(
            "# 🌱 SeedVision\n"
            "### Maize Germination & Root Detection\n"
            "Upload an image to detect seed stages and estimate the germination percentage."
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=320):
                input_image = gr.Image(
                    type="filepath",
                    label="Input image",
                    height=380,
                )
                run_button = gr.Button("Analyze image", variant="primary", size="lg")

                # Sample images are loaded from ./examples (or the directory in
                # SEEDVISION_EXAMPLES_DIR). Clicking a thumbnail fills the input;
                # the user then presses Analyze image to run local MNN inference.
                gr.Markdown(
                    "**Demo set recommendation:** include 3 original-domain images "
                    "and 2 domain-shift images among the first five examples."
                )
                example_images = discover_example_images()
                if len(example_images) >= MIN_EXAMPLE_IMAGES:
                    gr.Examples(
                        examples=[[str(path)] for path in example_images],
                        inputs=[input_image],
                        examples_per_page=5,
                        label=f"Try sample images ({len(example_images)} available)",
                    )
                else:
                    gr.Markdown(
                        f"**Add at least {MIN_EXAMPLE_IMAGES} sample images** to `{EXAMPLES_DIR}` "
                        f"to enable the examples gallery. Found {len(example_images)} image(s). "
                        "Use a mix of original-domain images and different-background / "
                        "domain-shift images so the demo shows both strengths and limitations."
                    )

                with gr.Accordion("Advanced inference settings", open=False):
                    model_path = gr.Textbox(
                        value="models/best3.mnn",
                        label="MNN model path",
                    )
                    tta = gr.Dropdown(
                        choices=["none", "hflip", "flips", "color", "all"],
                        value="none",
                        label="Test-time augmentation",
                        info="TTA runs additional image views and may increase inference time. Start with none.",
                    )
                    root_association_gap_ratio = gr.Slider(
                        minimum=0.1,
                        maximum=2.0,
                        step=0.05,
                        value=DEFAULT_ROOT_ASSOCIATION_GAP_RATIO,
                        label="Root-to-seed association tolerance",
                        info=(
                            "Maximum gap between a root box and seed box, as a fraction "
                            "of the seed-box diagonal. Increase if attached roots are missed; "
                            "decrease if nearby unrelated roots are matched."
                        ),
                    )
                    use_letterbox = gr.Checkbox(
                        value=False,
                        label="Preserve aspect ratio (letterbox)",
                        info=(
                            "On: pad the bottom/right before resizing. "
                            "Off: stretch directly to 1024 × 1024. Use the option that matches training."
                        ),
                    )
                    backend = gr.Dropdown(
                        choices=["CPU", "OPENCL", "OPENGL", "VULKAN", "NN", "CUDA", "TRT", "METAL", "HIAI"],
                        value="CPU",
                        label="MNN backend",
                    )
                    precision = gr.Dropdown(
                        choices=["normal", "low", "high", "lowBF"],
                        value="normal",
                        label="Precision",
                    )
                    thread = gr.Slider(
                        minimum=1,
                        maximum=16,
                        step=1,
                        value=4,
                        label="CPU threads",
                    )
                    conf_threshold = gr.Slider(
                        minimum=0.01,
                        maximum=0.95,
                        step=0.01,
                        value=DEFAULT_CONF_THRESHOLD,
                        label="Confidence threshold",
                    )
                    iou_threshold = gr.Slider(
                        minimum=0.05,
                        maximum=0.95,
                        step=0.05,
                        value=DEFAULT_IOU_THRESHOLD,
                        label="NMS IoU threshold",
                    )
                    with gr.Accordion("Color TTA parameters", open=False):
                        hue_shift = gr.Slider(
                            minimum=-20,
                            maximum=20,
                            step=1,
                            value=4,
                            label="Hue shift (OpenCV HSV units)",
                        )
                        saturation_gain = gr.Slider(
                            minimum=0.5,
                            maximum=2.0,
                            step=0.05,
                            value=1.15,
                            label="Saturation gain",
                        )
                        value_gain = gr.Slider(
                            minimum=0.5,
                            maximum=2.0,
                            step=0.05,
                            value=1.10,
                            label="Value / brightness gain",
                        )
                        mixup_alpha = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            step=0.05,
                            value=0.8,
                            label="HSV blend alpha",
                        )

            with gr.Column(scale=1, min_width=360):
                output_image = gr.Image(
                    type="pil",
                    label="Model detections",
                    height=380,
                )
                with gr.Row():
                    seed_count_output = gr.Number(
                        label="Detected seeds",
                        precision=0,
                        interactive=False,
                    )
                    germinated_seed_count_output = gr.Number(
                        label="Estimated germinated seeds",
                        precision=0,
                        interactive=False,
                    )
                    roots_count_output = gr.Number(
                        label="Root detections (seed structures)",
                        precision=0,
                        interactive=False,
                    )
                with gr.Row():
                    germination_pct_output = gr.Number(
                        label="Estimated germination (%)",
                        precision=1,
                        interactive=False,
                    )
                    root_confirmed_seed_output = gr.Number(
                        label="Seeds with root evidence",
                        precision=0,
                        interactive=False,
                    )

        gr.Markdown("### Seed-level interpretation")
        seed_table = gr.Dataframe(
            headers=[
                "Seed ID",
                "Model class",
                "Primary-root boxes",
                "Secondary-root boxes",
                "Evidence",
                "Final status",
            ],
            datatype=["str", "str", "number", "number", "str", "str"],
            interactive=False,
            label="One row per detected seed",
        )
        gr.Markdown("### Raw model detection breakdown")
        class_table = gr.Dataframe(
            headers=["Class", "Detections", "Mean confidence", "Share of seed detections"],
            datatype=["str", "number", "number", "str"],
            interactive=False,
            label="Model predictions by class (root rows are structures, not seeds)",
        )
        output_summary = gr.Textbox(
            label="How the estimate was calculated",
            lines=15,
            interactive=False,
        )
        gr.Markdown(
            "**How to read the results:** Every `ungerminated`, `germinating`, or "
            "`germinated` detection represents one seed. Primary and secondary roots are "
            "parts of seeds, not additional seeds. The app marks a seed as germinated when "
            "its model class is `germinating`/`germinated`, or when at least one root box is "
            "associated with it. The seed-level table shows the raw model class, root boxes "
            "assigned to that seed, and the final interpretation. Each seed is counted once.\n\n"
            "Root-to-seed association is based on bounding-box distance, not a biological "
            "segmentation or identity model. Inspect the S1/S2 labels and table, especially "
            "when seeds are close together. This is an image-based estimate, not a validated "
            "seed-lot germination test."
        )

        inputs = [
            input_image,
            model_path,
            precision,
            backend,
            thread,
            tta,
            conf_threshold,
            iou_threshold,
            hue_shift,
            saturation_gain,
            value_gain,
            mixup_alpha,
            root_association_gap_ratio,
            use_letterbox,
        ]
        outputs = [
            output_image,
            seed_count_output,
            germinated_seed_count_output,
            germination_pct_output,
            roots_count_output,
            root_confirmed_seed_output,
            class_table,
            seed_table,
            output_summary,
        ]

        run_button.click(
            fn=run_inference,
            inputs=inputs,
            outputs=outputs,
        )

    return demo


if __name__ == "__main__":
    app = build_gradio_app()
    # Set share=True only when you intentionally need a temporary public link.
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
