"""Train, tune, and run voxel-wise logistic regression for pancreas CT segmentation."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import joblib
import numpy as np
from packaging.version import Version
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

CLASS_IDS = (0, 1, 2)
CLASS_NAMES = {0: "background", 1: "pancreas", 2: "tumour"}
NEIGHBOUR_OFFSETS = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
)
DEFAULT_DATA_DIR = Path("data/processed")
DEFAULT_MODEL_PATH = Path("data/models/logistic_regression.joblib")
DEFAULT_RESULTS_DIR = Path("data/results/logistic_regression")
DEFAULT_PREDICTIONS_DIR = Path("data/predictions/logistic_regression")
DEFAULT_BATCH_SIZE = 100_000
TUNING_SEED = 42


def target_labels(label: np.ndarray, target: str) -> np.ndarray:
    """Return labels for multiclass segmentation or tumour-vs-rest."""
    if target == "multiclass":
        return label
    if target == "tumour":
        return (label == 2).astype(np.uint8)
    raise ValueError(f"Unsupported target: {target}")


def extract_features(image: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    """Extract the edge-padded 3x3x3 normalized-intensity patch at each voxel."""
    if image.ndim != 3:
        raise ValueError(f"Expected a 3D image, got shape {image.shape}")
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("Coordinates must have shape (n_voxels, 3)")

    coordinates = coordinates.astype(np.intp, copy=False)
    if coordinates.size and (
        np.any(coordinates < 0)
        or any(np.any(coordinates[:, axis] >= image.shape[axis]) for axis in range(3))
    ):
        raise ValueError("Voxel coordinates are outside the image bounds")

    features = np.empty((len(coordinates), len(NEIGHBOUR_OFFSETS)), dtype=np.float32)
    for column, offset in enumerate(NEIGHBOUR_OFFSETS):
        indices = tuple(
            np.clip(coordinates[:, axis] + offset[axis], 0, image.shape[axis] - 1)
            for axis in range(3)
        )
        features[:, column] = image[indices]
    return features


def _sample_training_data(
    data_dir: Path,
    case_names: list[str],
    target: str,
    samples_per_class: int,
    samples_per_class_per_case: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    class_ids = (0, 1) if target == "tumour" else CLASS_IDS
    class_features: dict[int, list[np.ndarray]] = {class_id: [] for class_id in class_ids}

    for case_name in case_names:
        case_path = data_dir / f"{case_name}.npz"
        if not case_path.is_file():
            raise FileNotFoundError(f"Processed case is missing: {case_path}")
        with np.load(case_path) as case:
            image = case["image"].astype(np.float32, copy=False)
            labels = target_labels(case["label"], target)
        if image.ndim != 3 or labels.ndim != 3:
            raise ValueError(f"Expected a 3D image and label for {case_name}")
        if image.shape != labels.shape:
            raise ValueError(
                f"Image and label shapes differ for {case_name}: "
                f"{image.shape} != {labels.shape}"
            )

        flat_labels = labels.ravel()
        for class_id in class_ids:
            voxels = np.flatnonzero(flat_labels == class_id)
            count = min(len(voxels), samples_per_class_per_case)
            if count == 0:
                continue
            selected = rng.choice(voxels, size=count, replace=False)
            coordinates = np.column_stack(np.unravel_index(selected, labels.shape))
            class_features[class_id].append(extract_features(image, coordinates))

    features_by_class: list[np.ndarray] = []
    labels_by_class: list[np.ndarray] = []
    for class_id in class_ids:
        samples = class_features[class_id]
        if not samples:
            raise ValueError(
                f"No training voxels for class {class_id}; check the labels and split"
            )
        class_data = np.concatenate(samples, axis=0)
        count = min(len(class_data), samples_per_class)
        if count < len(class_data):
            selected = rng.choice(len(class_data), size=count, replace=False)
            class_data = class_data[selected]
        features_by_class.append(class_data)
        labels_by_class.append(np.full(count, class_id, dtype=np.uint8))

    return np.concatenate(features_by_class), np.concatenate(labels_by_class)


def _load_splits(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8") as split_file:
        splits = json.load(split_file)
    required = ("train", "val", "test")
    if not all(isinstance(splits.get(name), list) for name in required):
        raise ValueError(f"{path} must contain train, val, and test case lists")
    if any(not names for names in (splits[name] for name in required)):
        raise ValueError("Train, validation, and test splits must all be non-empty")
    if any(not isinstance(case, str) for name in required for case in splits[name]):
        raise ValueError("Split entries must be case-name strings")
    if len(set(splits["train"] + splits["val"] + splits["test"])) != sum(
        len(splits[name]) for name in required
    ):
        raise ValueError("Patient cases overlap between train, validation, and test")
    return splits


def _predict_volume(
    classifier: LogisticRegression, image: np.ndarray, batch_size: int
) -> np.ndarray:
    prediction = np.empty(image.shape, dtype=np.uint8)
    flat_prediction = prediction.ravel()
    for start in range(0, image.size, batch_size):
        flat_indices = np.arange(start, min(start + batch_size, image.size))
        coordinates = np.column_stack(np.unravel_index(flat_indices, image.shape))
        features = extract_features(image, coordinates)
        flat_prediction[start : start + len(flat_indices)] = classifier.predict(features)
    return prediction


def _save_artifact(
    path: Path,
    classifier: LogisticRegression,
    target: str,
    config: dict[str, Any],
    train_cases: list[str] | tuple[str, ...],
    selection: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    class_ids = (0, 1) if target == "tumour" else CLASS_IDS
    joblib.dump(
        {
            "classifier": classifier,
            "target": target,
            "class_ids": class_ids,
            "config": config,
            "train_cases": tuple(train_cases),
            "selection": selection,
        },
        path,
    )


def _load_artifact(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Trained model is missing: {path}; run `train` first")
    artifact = joblib.load(path)
    if not isinstance(artifact, dict):
        raise ValueError(f"Model artifact at {path} is not a logistic-regression artifact")
    classifier = artifact.get("classifier")
    if (
        not isinstance(classifier, LogisticRegression)
        or getattr(classifier, "n_features_in_", None) != len(NEIGHBOUR_OFFSETS)
    ):
        raise ValueError(
            f"Model artifact at {path} is incompatible with the 27-feature "
            "logistic-regression model; retrain it with this version."
        )
    return artifact


def train(args: argparse.Namespace) -> None:
    """Fit the baseline classifier and save its configuration and training cases."""
    splits = _load_splits(args.splits)
    features, labels = _sample_training_data(
        args.data,
        splits["train"],
        args.target,
        args.samples_per_class,
        args.samples_per_class_per_case,
        args.seed,
    )
    classifier = LogisticRegression(
        C=args.c,
        l1_ratio=0.0,
        solver="lbfgs",
        max_iter=args.max_iter,
        class_weight="balanced",
        random_state=args.seed,
    )
    classifier.fit(features, labels)

    config = {
        "C": args.c,
        "l1_ratio": 0.0,
        "penalty": "l2",
        "solver": "lbfgs",
        "max_iter": args.max_iter,
        "class_weight": "balanced",
        "samples_per_class": args.samples_per_class,
        "samples_per_class_per_case": args.samples_per_class_per_case,
        "seed": args.seed,
        "feature": "edge-padded 3x3x3 normalized CT intensity patch",
    }
    _save_artifact(args.model, classifier, args.target, config, splits["train"])
    print(f"Trained on {len(labels):,} sampled voxels; saved model to {args.model}")
    for class_id in np.unique(labels):
        class_name = (
            ("non-tumour" if class_id == 0 else "tumour")
            if args.target == "tumour"
            else CLASS_NAMES[int(class_id)]
        )
        print(f"  {class_name}: {(labels == class_id).sum():,}")


def _candidate_settings() -> dict[str, dict[str, Any]]:
    base = {
        "penalty": "L2",
        "C": 1.0,
        "weighting": "balanced",
        "sampling": "equal caps",
    }
    options = (
        ("GitHub default", {}),
        ("stronger regularization", {"C": 0.1}),
        ("weaker regularization", {"C": 10.0}),
        ("L1 regularization", {"penalty": "L1"}),
        ("more background weight", {"weighting": "4:1:1"}),
        (
            "more background samples",
            {"sampling": "4:1:1 caps", "weighting": "uniform"},
        ),
        (
            "combined",
            {"C": 0.1, "sampling": "4:1:1 caps", "weighting": "4:1:1"},
        ),
    )
    return {name: {**base, **changes} for name, changes in options}


def _make_candidate(
    settings: dict[str, Any], features: np.ndarray, labels: np.ndarray
) -> LogisticRegression:
    is_l1 = settings["penalty"] == "L1"
    parameters: dict[str, Any] = {
        "C": settings["C"],
        "solver": "saga" if is_l1 else "lbfgs",
        "class_weight": {
            "balanced": "balanced",
            "uniform": None,
            "4:1:1": {0: 4, 1: 1, 2: 1},
        }[settings["weighting"]],
        "max_iter": 3000 if is_l1 else 500,
        "random_state": TUNING_SEED,
    }
    if Version(sklearn_version) >= Version("1.8"):
        parameters["l1_ratio"] = float(is_l1)
    else:
        parameters["penalty"] = settings["penalty"].lower()
    classifier = LogisticRegression(**parameters)
    classifier.fit(features.astype(np.float64), labels)
    return classifier


def _is_default_artifact(
    artifact: dict[str, Any], train_cases: list[str]
) -> bool:
    config = artifact["config"]
    return (
        artifact["target"] == "multiclass"
        and config.get("C") == 1.0
        and config.get("penalty") == "l2"
        and config.get("l1_ratio") == 0.0
        and config.get("solver") == "lbfgs"
        and config.get("max_iter") == 500
        and config.get("class_weight") == "balanced"
        and config.get("samples_per_class") == 10_000
        and config.get("samples_per_class_per_case") == 250
        and config.get("seed") == TUNING_SEED
        and tuple(artifact.get("train_cases", ())) == tuple(train_cases)
    )


def _dice_from_confusion(matrix: np.ndarray, class_id: int) -> float:
    denominator = int(matrix[class_id, :].sum() + matrix[:, class_id].sum())
    return (
        2.0 * int(matrix[class_id, class_id]) / denominator
        if denominator
        else float("nan")
    )


def _compare_case(
    classifiers: dict[str, LogisticRegression],
    image: np.ndarray,
    truth: np.ndarray,
    batch_size: int,
) -> dict[str, dict[str, float]]:
    matrices = {
        name: np.zeros((len(CLASS_IDS), len(CLASS_IDS)), dtype=np.int64)
        for name in classifiers
    }
    flat_truth = truth.ravel()
    with threadpool_limits(limits=1):
        for start in range(0, image.size, batch_size):
            stop = min(start + batch_size, image.size)
            coordinates = np.column_stack(
                np.unravel_index(np.arange(start, stop), image.shape)
            )
            features = extract_features(image, coordinates)
            for name, classifier in classifiers.items():
                prediction = classifier.predict(features)
                codes = len(CLASS_IDS) * flat_truth[start:stop].astype(np.intp) + prediction
                matrices[name] += np.bincount(
                    codes, minlength=len(CLASS_IDS) ** 2
                ).reshape((len(CLASS_IDS), len(CLASS_IDS)))

    return {
        name: {
            "pancreas": _dice_from_confusion(matrix, 1),
            "tumour": _dice_from_confusion(matrix, 2),
        }
        for name, matrix in matrices.items()
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def tune(args: argparse.Namespace) -> None:
    """Select among the prespecified classifiers using validation tumour Dice."""
    splits = _load_splits(args.splits)
    artifact = _load_artifact(args.model)
    if artifact["target"] != "multiclass":
        raise ValueError("Candidate selection is defined for the multiclass target only")

    settings = _candidate_settings()
    features, labels = _sample_training_data(
        args.data,
        splits["train"],
        "multiclass",
        10_000,
        250,
        TUNING_SEED,
    )
    subsets = {"equal caps": np.arange(len(labels))}
    rng = np.random.default_rng(TUNING_SEED)
    subsets["4:1:1 caps"] = np.concatenate(
        [
            rng.choice(indices, min(len(indices), limit), replace=False)
            for class_id, limit in enumerate((10_000, 2_500, 2_500))
            for indices in [np.flatnonzero(labels == class_id)]
        ]
    )

    classifiers: dict[str, LogisticRegression] = {}
    details: dict[str, dict[str, Any]] = {}
    for name, candidate in settings.items():
        indices = subsets[candidate["sampling"]]
        if name == "GitHub default":
            if _is_default_artifact(artifact, splits["train"]):
                classifier = artifact["classifier"]
            else:
                classifier = LogisticRegression(
                    C=1.0,
                    l1_ratio=0.0,
                    solver="lbfgs",
                    max_iter=500,
                    class_weight="balanced",
                    random_state=TUNING_SEED,
                )
                classifier.fit(features[indices], labels[indices])
        else:
            classifier = _make_candidate(
                candidate, features[indices], labels[indices]
            )
        classifiers[name] = classifier
        details[name] = {
            **candidate,
            "solver": classifier.get_params()["solver"],
            "fit_iterations": int(np.max(classifier.n_iter_)),
            "iteration_limit": int(classifier.get_params()["max_iter"]),
            "sample_counts": np.bincount(labels[indices], minlength=len(CLASS_IDS)).tolist(),
        }

    case_rows: list[dict[str, Any]] = []
    for index, case_name in enumerate(splits["val"], start=1):
        case_path = args.data / f"{case_name}.npz"
        if not case_path.is_file():
            raise FileNotFoundError(f"Processed case is missing: {case_path}")
        with np.load(case_path) as case:
            image = case["image"].astype(np.float32, copy=False)
            truth = case["label"]
        if (
            image.ndim != 3
            or image.shape != truth.shape
            or not np.isin(truth, CLASS_IDS).all()
        ):
            raise ValueError(f"Invalid case geometry or labels: {case_name}")
        scores = _compare_case(classifiers, image, truth, args.batch_size)
        for candidate_name, candidate_scores in scores.items():
            case_rows.append(
                {"candidate": candidate_name, "case": case_name, **candidate_scores}
            )
        print(f"Validation {index}/{len(splits['val'])}: {case_name}", flush=True)

    means = {
        name: {
            metric: (
                float(np.nanmean([row[metric] for row in case_rows if row["candidate"] == name]))
                if any(
                    row["candidate"] == name and np.isfinite(row[metric])
                    for row in case_rows
                )
                else float("nan")
            )
            for metric in ("tumour", "pancreas")
        }
        for name in settings
    }
    for name, candidate in settings.items():
        details[name]["converged"] = (
            details[name]["fit_iterations"] < details[name]["iteration_limit"]
        )
        details[name]["validation_tumour_dice"] = (
            means[name]["tumour"] if np.isfinite(means[name]["tumour"]) else None
        )
        details[name]["validation_pancreas_dice"] = (
            means[name]["pancreas"] if np.isfinite(means[name]["pancreas"]) else None
        )

    eligible = [
        name
        for name in settings
        if details[name]["converged"] and np.isfinite(means[name]["tumour"])
    ]
    if not eligible:
        raise ValueError(
            "No converged candidate has a defined validation tumour Dice score"
        )
    winner = max(eligible, key=lambda name: means[name]["tumour"])
    selection = {
        "selected": winner,
        "selection_metric": "mean per-case validation tumour Dice",
        "tie_break": "first candidate in the prespecified order",
        "seed": TUNING_SEED,
        "scikit_learn_version": sklearn_version,
        "notebook_source_commit": "8a7e132c732cad7478a6a57d225c423f74ed5786",
        "candidates": details,
    }
    artifact.update(
        {
            "classifier": classifiers[winner],
            "target": "multiclass",
            "class_ids": CLASS_IDS,
            "config": details[winner],
            "selection": selection,
        }
    )
    joblib.dump(artifact, args.model)

    args.results.mkdir(parents=True, exist_ok=True)
    _write_csv(
        args.results / "validation_by_case.csv",
        ["candidate", "case", "tumour", "pancreas"],
        case_rows,
    )
    summary_rows = [
        {
            "candidate": name,
            **details[name],
        }
        for name in settings
    ]
    _write_csv(
        args.results / "validation_candidates.csv",
        [
            "candidate",
            "penalty",
            "C",
            "weighting",
            "sampling",
            "solver",
            "fit_iterations",
            "iteration_limit",
            "sample_counts",
            "converged",
            "validation_tumour_dice",
            "validation_pancreas_dice",
        ],
        [
            {**row, "sample_counts": json.dumps(row["sample_counts"])}
            for row in summary_rows
        ],
    )
    settings_path = args.results / "settings.json"
    settings_path.write_text(
        json.dumps(selection, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Selected settings: {winner}")
    print(
        f"Validation tumour Dice: {means[winner]['tumour']:.5f}; "
        f"pancreas Dice: {means[winner]['pancreas']:.5f}"
    )
    print(f"Saved candidate metrics to {args.results}")
    print(f"Updated model artifact: {args.model}")


def _summary(values: list[float]) -> dict[str, float | int | None]:
    finite_values = [value for value in values if np.isfinite(value)]
    return {
        "mean": mean(finite_values) if finite_values else None,
        "std": stdev(finite_values) if len(finite_values) > 1 else None,
        "count": len(finite_values),
        "total_cases": len(values),
    }


def predict(args: argparse.Namespace) -> None:
    """Predict one split, save case masks, and report mean per-case Dice."""
    splits = _load_splits(args.splits)
    artifact = _load_artifact(args.model)
    classifier: LogisticRegression = artifact["classifier"]
    target = artifact["target"]
    class_ids = tuple(artifact["class_ids"])
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for index, case_name in enumerate(splits[args.split], start=1):
        case_path = args.data / f"{case_name}.npz"
        if not case_path.is_file():
            raise FileNotFoundError(f"Processed case is missing: {case_path}")
        with np.load(case_path) as case:
            image = case["image"].astype(np.float32, copy=False)
            truth = target_labels(case["label"], target)
        if image.ndim != 3 or truth.ndim != 3:
            raise ValueError(f"Expected a 3D image and label for {case_name}")
        if image.shape != truth.shape:
            raise ValueError(
                f"Image and label shapes differ for {case_name}: "
                f"{image.shape} != {truth.shape}"
            )

        start_time = time.perf_counter()
        prediction = _predict_volume(classifier, image, args.batch_size)
        inference_seconds = time.perf_counter() - start_time
        row: dict[str, Any] = {"case": case_name, "inference_seconds": inference_seconds}
        for class_id in class_ids:
            if class_id == 0:
                continue
            truth_mask = truth == class_id
            prediction_mask = prediction == class_id
            denominator = int(truth_mask.sum() + prediction_mask.sum())
            score = (
                2.0 * int(np.logical_and(truth_mask, prediction_mask).sum()) / denominator
                if denominator
                else float("nan")
            )
            metric_name = "tumour" if target == "tumour" else CLASS_NAMES[class_id]
            row[metric_name] = score
            row[f"{metric_name}_truth_voxels"] = int(truth_mask.sum())
            row[f"{metric_name}_prediction_voxels"] = int(prediction_mask.sum())
            row[f"{metric_name}_overlap_voxels"] = int(
                np.logical_and(truth_mask, prediction_mask).sum()
            )
        if target == "tumour":
            prediction *= 2
        prediction_path = args.out / f"{case_name}.npz"
        np.savez_compressed(
            prediction_path,
            prediction=prediction,
            inference_seconds=inference_seconds,
        )
        rows.append(row)
        print(f"Predicted {index}/{len(splits[args.split])}: {case_name} -> {prediction_path}")

    metric_names = [
        "tumour" if target == "tumour" else CLASS_NAMES[class_id]
        for class_id in class_ids
        if class_id != 0
    ]
    fieldnames = list(rows[0]) if rows else ["case", "inference_seconds", *metric_names]
    _write_csv(args.out / "metrics_by_case.csv", fieldnames, rows)
    summary = {metric: _summary([float(row[metric]) for row in rows]) for metric in metric_names}
    (args.out / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Mean per-case Dice on the {args.split} split:")
    for metric, scores in summary.items():
        score = scores["mean"]
        rendered_score = "n/a" if score is None else f"{score:.4f}"
        print(f"  {metric}: {rendered_score} ({scores['count']} cases)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser(
        "train", help="fit and save the logistic-regression baseline"
    )
    train_parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    train_parser.add_argument("--splits", type=Path, default=DEFAULT_DATA_DIR / "splits.json")
    train_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    train_parser.add_argument(
        "--target",
        choices=("multiclass", "tumour"),
        default="multiclass",
        help="segment all labels or tumour versus everything else",
    )
    train_parser.add_argument("--c", type=float, default=1.0)
    train_parser.add_argument("--max-iter", type=int, default=500)
    train_parser.add_argument("--samples-per-class", type=int, default=10_000)
    train_parser.add_argument("--samples-per-class-per-case", type=int, default=250)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.set_defaults(func=train)

    tune_parser = commands.add_parser(
        "tune",
        help="select among seven prespecified classifiers using validation tumour Dice",
    )
    tune_parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    tune_parser.add_argument("--splits", type=Path, default=DEFAULT_DATA_DIR / "splits.json")
    tune_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    tune_parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_DIR)
    tune_parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    tune_parser.set_defaults(func=tune)

    predict_parser = commands.add_parser(
        "predict", help="predict a labelled split and report mean per-case Dice"
    )
    predict_parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    predict_parser.add_argument("--splits", type=Path, default=DEFAULT_DATA_DIR / "splits.json")
    predict_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    predict_parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    predict_parser.add_argument("--out", type=Path, default=DEFAULT_PREDICTIONS_DIR)
    predict_parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    predict_parser.set_defaults(func=predict)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        if not np.isfinite(args.c) or args.c <= 0 or args.max_iter <= 0:
            raise ValueError("--c and --max-iter must be positive")
        if args.samples_per_class <= 0 or args.samples_per_class_per_case <= 0:
            raise ValueError("Sample limits must be positive")
    elif args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
