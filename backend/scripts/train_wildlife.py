
from pathlib import Path
import argparse
import shutil
import yaml

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = PROJECT_ROOT / "data.yaml"

CLASS_NAMES = {
    0: "leopard",
    1: "elephant",
    2: "wolf",
}

VALID_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}


def load_dataset_config():
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset config not found: {DATA_YAML}"
        )

    with open(DATA_YAML, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid dataset YAML configuration.")

    configured_names = config.get("names", {})

    if isinstance(configured_names, list):
        configured_names = {
            index: name
            for index, name in enumerate(configured_names)
        }

    configured_names = {
        int(index): str(name).lower()
        for index, name in configured_names.items()
    }

    if configured_names != CLASS_NAMES:
        raise ValueError(
            f"Incorrect class mapping.\n"
            f"Expected: {CLASS_NAMES}\n"
            f"Received: {configured_names}"
        )

    dataset_path = Path(config.get("path", "datasets/wildlife3"))

    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path

    dataset_path = dataset_path.resolve()

    config["path"] = str(dataset_path)
    config["names"] = CLASS_NAMES
    config["nc"] = len(CLASS_NAMES)

    return config, dataset_path


def validate_label_file(label_path, image_path):
    errors = []

    if not label_path.exists():
        return [
            f"Missing label file for image: {image_path.name}"
            f"(expected {label_path.name})"
        ]

    try:
        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

    except Exception as error:
        return [f"Cannot read {label_path.name}: {error}"]

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            errors.append(
                f"{label_path.name}:{line_number} "
                f"Expected 5 values, received {len(parts)}"
            )
            continue

        try:
            class_id = int(parts[0])
            values = [float(value) for value in parts[1:]]
        except ValueError:
            errors.append(
                f"{label_path.name}:{line_number} "
                "Contains non-numeric values"
            )
            continue

        x_center, y_center, width, height = values

        if class_id not in CLASS_NAMES:
            errors.append(
                f"{label_path.name}:{line_number} "
                f"Invalid class ID: {class_id}"
            )

        if not all(
            0.0 <= value <= 1.0
            for value in values
        ):
            errors.append(
                f"{label_path.name}:{line_number} "
                "Coordinates must be normalized between 0 and 1"
            )

        if width <= 0 or height <= 0:
            errors.append(
                f"{label_path.name}:{line_number} "
                "Bounding box width/height must be positive"
            )

        if x_center - width / 2 < 0 or x_center + width / 2 > 1:
            errors.append(
                f"{label_path.name}:{line_number} "
                "Bounding box exceeds horizontal image boundary"
            )

        if y_center - height / 2 < 0 or y_center + height / 2 > 1:
            errors.append(
                f"{label_path.name}:{line_number} "
                "Bounding box exceeds vertical image boundary"
            )

    return errors


def validate_split(dataset_root, split):
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Image directory missing: {image_dir}"
        )

    if not label_dir.exists():
        raise FileNotFoundError(
            f"Label directory missing: {label_dir}"
        )

    images = [
        path for path in image_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VALID_EXTENSIONS
    ]

    if not images:
        raise RuntimeError(
            f"No images found in {image_dir}"
        )

    class_counts = {
        name: 0 for name in CLASS_NAMES.values()
    }

    total_annotations = 0
    missing_labels = 0
    errors = []

    for image_path in images:
        label_path = (
            label_dir / image_path.relative_to(image_dir)
        ).with_suffix(".txt")

        image_errors = validate_label_file(
            label_path,
            image_path
        )

        if not label_path.exists():
            missing_labels += 1

        errors.extend(image_errors)

        if image_errors:
            continue

        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        for line in lines:
            if not line.strip():
                continue

            class_id = int(line.split()[0])

            class_counts[CLASS_NAMES[class_id]] += 1
            total_annotations += 1

    print(f"\n{'=' * 50}")
    print(f"{split.upper()} DATASET")
    print(f"{'=' * 50}")
    print(f"Images: {len(images)}")
    print(f"Annotations: {total_annotations}")

    for class_name, count in class_counts.items():
        print(f"{class_name.capitalize():12}: {count}")

    print(f"Missing labels: {missing_labels}")
    print(f"Errors: {len(errors)}")

    if errors:
        print("\nDataset validation errors:")

        for error in errors[:30]:
            print(f"  - {error}")

        if len(errors) > 30:
            print(f"  ... and {len(errors) - 30} more errors")

        raise RuntimeError(
            f"{split} dataset contains invalid annotations."
        )

    if missing_labels:
        raise RuntimeError(
            f"{split} dataset has missing label files. "
            "Create empty .txt files for background-only images."
        )

    if total_annotations == 0:
        raise RuntimeError(
            f"{split} contains no animal annotations."
        )

    return {
        "images": len(images),
        "annotations": total_annotations,
        "class_counts": class_counts,
    }


def validate_dataset():
    config, dataset_root = load_dataset_config()

    train_stats = validate_split(dataset_root, "train")
    val_stats = validate_split(dataset_root, "val")

    test_stats = None

    test_image_dir = dataset_root / "images" / "test"

    if test_image_dir.exists():
        test_stats = validate_split(dataset_root, "test")

    print("\nDataset validation passed.")
    print(f"Dataset root: {dataset_root}")

    return config, train_stats, val_stats, test_stats


def train(args):
    config, train_stats, val_stats, test_stats = validate_dataset()

    print("\n" + "=" * 50)
    print("NIGHTFIELD TRAINING CONFIGURATION")
    print("=" * 50)

    print(f"Model: {args.model}")
    print(f"Classes: {list(CLASS_NAMES.values())}")
    print(f"Epochs: {args.epochs}")
    print(f"Image size: {args.imgsz}")
    print(f"Batch size: {args.batch}")
    print(f"Workers: {args.workers}")
    print(f"Device: {args.device}")
    print(f"AMP: {args.amp}")

    model = YOLO(args.model)

    run_name = "leopard_elephant_wolf_cpu"

    run_directory = (
        PROJECT_ROOT
        / "runs"
        / "nightfield"
        / run_name
    )

    print("\nStarting Nightfield training...")

    model.train(
        data=config,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,

        project=str(PROJECT_ROOT / "runs" / "nightfield"),
        name=run_name,
        exist_ok=True,

        pretrained=True,
        patience=20,
        save=True,
        save_period=10,
        cache=False,

        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=2,
        cos_lr=True,

        hsv_h=0.0,
        hsv_s=0.10,
        hsv_v=0.20,

        degrees=5.0,
        translate=0.05,
        scale=0.30,
        shear=0.0,
        perspective=0.0,

        fliplr=0.5,
        flipud=0.0,

        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=10,

        amp=args.amp,
        plots=True,
        verbose=True,
        seed=42,
        deterministic=True,
    )

    best_weights = run_directory / "weights" / "best.pt"

    if not best_weights.exists():
        raise FileNotFoundError(
            f"Training finished but best weights not found: "
            f"{best_weights}"
        )

    print("\nTraining complete.")
    print(f"Best weights: {best_weights}")

    best_model = YOLO(str(best_weights))

    print("\nEvaluating validation dataset...")

    metrics = best_model.val(
        data=config,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        split="val",
        plots=True,
    )

    print("\nValidation metrics:")
    print(metrics)

    destination = (
        PROJECT_ROOT
        / "models"
        / "nightfield_wildlife_best.pt"
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(best_weights, destination)

    print("\n" + "=" * 50)
    print("NIGHTFIELD MODEL SAVED")
    print("=" * 50)
    print(f"Model: {destination}")
    print(f"Size: {destination.stat().st_size / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train Nightfield 3-class thermal wildlife detector"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Base pretrained YOLO model",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
    )

    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable mixed precision training when supported",
    )

    args = parser.parse_args()

    train(args)
