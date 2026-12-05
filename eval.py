"""Evaluate HeteroTalk predictions on BIWI Test-A or VOCASET test-other."""

import argparse
import pickle
from pathlib import Path

import numpy as np

from heterotalk.benchmark import DATASETS, test_clips


LIP_PAIRS = {
    "biwi": ((366, 21538), (12773, 10665), (21688, 22962), (10235, 21152), (10117, 14028)),
    "vocaset": ((2865, 2907), (2866, 2938), (3546, 3504), (1751, 1849), (1750, 1804)),
}
# Multipliers for the LVE, MOD and FDD columns of Table 1, in that order.
TABLE_SCALES = {"biwi": (1e4, 1e3, 1e5), "vocaset": (1e5, 1e3, 1e7)}


def read_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream, encoding="latin1")


def vertex_indices(values, vertices, name):
    ids = np.asarray(values)
    if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a nonempty list of vertex indices.")
    if ids.min() < 0 or ids.max() >= vertices:
        raise ValueError(f"{name} contains an index outside the {vertices}-vertex mesh.")
    return np.unique(ids)


def load_regions(data_dir, dataset, vertices):
    paths = [data_dir / "regions" / filename for filename in ("lve.txt", "fdd.txt")]
    if dataset == "vocaset" and not any(path.exists() for path in paths):
        masks = read_pickle(data_dir / "FLAME_masks.pkl")
        lips = masks["lips"]
        upper = np.concatenate((masks["forehead"], masks["eye_region"]))
    else:
        lips, upper = (
            [int(token) for token in path.read_text().replace(",", " ").split()]
            for path in paths
        )
    return vertex_indices(lips, vertices, "LVE mask"), vertex_indices(upper, vertices, "FDD mask")


def load_motion(path, vertices):
    motion = np.load(path, allow_pickle=False, mmap_mode="r")
    if motion.ndim == 2 and motion.shape[1] == 3 * vertices:
        motion = motion.reshape(len(motion), vertices, 3)
    if motion.ndim != 3 or motion.shape[1:] != (vertices, 3) or not len(motion):
        raise ValueError(f"{path}: expected a nonempty sequence of {vertices} XYZ vertices, got {motion.shape}.")
    if motion.dtype.kind != "f" or not np.isfinite(motion).all():
        raise ValueError(f"{path}: expected finite floating-point coordinates.")
    return motion


def facial_dynamics(motion, neutral, upper):
    displacement = motion[:, upper] - neutral[upper]
    energy = np.sum(np.square(displacement), axis=-1)
    return np.std(energy, axis=0).mean()


def clip_metrics(prediction, target, neutral, lips, upper, pairs):
    frames = min(len(prediction), len(target))
    prediction = prediction[:frames]
    target = target[:frames]
    lip_error = np.sum(np.square(prediction[:, lips] - target[:, lips]), axis=-1)
    lve = lip_error.max(axis=1).mean()

    top, bottom = pairs.T
    predicted_opening = np.linalg.norm(prediction[:, top] - prediction[:, bottom], axis=-1)
    target_opening = np.linalg.norm(target[:, top] - target[:, bottom], axis=-1)
    mod = np.abs(predicted_opening - target_opening).mean()

    fdd = facial_dynamics(target, neutral, upper) - facial_dynamics(prediction, neutral, upper)
    return np.array([lve, mod, fdd], dtype=np.float64)


def require_files(paths, label):
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)}/{len(paths)} {label} files. First missing: {missing[0]}")


def evaluate(dataset, data_dir, pred_dir, gt_fps):
    spec = DATASETS[dataset]
    vertices = spec.vertex_dim // 3
    clips = list(test_clips(dataset))
    target_dir = data_dir / "vertices_npy"
    targets = [target_dir / f"{stem}.npy" for stem, _, _ in clips]
    predictions = [
        [pred_dir / f"{stem}_condition_{style}.npy" for style in styles]
        for stem, _, styles in clips
    ]
    require_files(targets, "ground-truth")
    require_files([path for group in predictions for path in group], "prediction")
    templates = read_pickle(data_dir / "templates.pkl")
    lips, upper = load_regions(data_dir, dataset, vertices)
    pairs = np.asarray(LIP_PAIRS[dataset])
    clip_scores = []
    for (_, speaker, _), target_path, pred_paths in zip(clips, targets, predictions):
        neutral = np.asarray(templates[speaker], dtype=np.float32).reshape(vertices, 3)
        if not np.isfinite(neutral).all():
            raise ValueError(f"Template for {speaker} contains non-finite coordinates.")
        target = load_motion(target_path, vertices)[::gt_fps // spec.fps]
        style_scores = [
            clip_metrics(load_motion(path, vertices), target, neutral, lips, upper, pairs)
            for path in pred_paths
        ]
        clip_scores.append(np.mean(style_scores, axis=0))
    return np.mean(clip_scores, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--data-dir", type=Path, help="Prepared dataset directory containing vertices_npy and templates.pkl.")
    parser.add_argument("--pred-dir", type=Path, help="Directory containing the mesh sequences saved by infer.py.")
    parser.add_argument("--gt-fps", type=int, help="Ground-truth frame rate. Defaults to 25 for BIWI and 60 for VOCASET.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    dataset = args.dataset
    input_rates = (25,) if dataset == "biwi" else (60, 30)
    rate = args.gt_fps if args.gt_fps is not None else input_rates[0]
    if rate not in input_rates:
        parser.error(f"--gt-fps for {dataset} must be one of {input_rates}.")
    data_dir = args.data_dir or root / "data" / DATASETS[dataset].model_name
    pred_dir = args.pred_dir or root / "outputs" / dataset
    try:
        raw = evaluate(dataset, data_dir, pred_dir, rate)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    lve, mod, fdd = raw * TABLE_SCALES[dataset]
    clips = list(test_clips(dataset))
    print(f"{dataset} | {len(clips)} recordings | {sum(len(styles) for _, _, styles in clips)} predictions")
    print(f"LVE {lve:.4f}   MOD {mod:.4f}   FDD {fdd:.4f}   (Table 1 scale)")


if __name__ == "__main__":
    main()
