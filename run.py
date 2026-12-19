"""Run the Minecraft visible-hazard experiment, from data download to figures."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch

from data_loader import (resolve_revision, load_metadata, sample_metadata, summarize, load_images,
                         DEFAULT_HAZARDS, CONDITIONS, IMAGE_SIZE)
from models import logistic, probability, compare_embeddings, train_cnn, cnn_probability
from visuals import evaluate, performance_figure, embedding_figure, environment_figure, cam_figure

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="main", help="CraftSight commit hash (main is resolved and cached)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cam-seed", type=int, default=None,
                        help="Random seed for CAM examples only (does not affect training)")
    parser.add_argument("--cam-variants", type=int, default=1,
                        help="Number of independently sampled CAM panels to save after one training run")
    parser.add_argument("--hazards", nargs="+", default=list(DEFAULT_HAZARDS),
                        choices=DEFAULT_HAZARDS, help="Visible hazards defining the binary target")
    parser.add_argument("--metadata-only", action="store_true", help="Inspect label counts without images")
    parser.add_argument("--download-only", action="store_true", help="Download selected images without training")
    parser.add_argument("--quick", action="store_true", help="Small end-to-end pilot")
    parser.add_argument("--all-images", action="store_true", help="Use all eligible labeled screenshots")
    parser.add_argument("--train-cap", type=int, default=1000)
    parser.add_argument("--val-cap", type=int, default=250)
    parser.add_argument("--test-cap", type=int, default=300)
    parser.add_argument("--ae-epochs", type=int, default=10)
    parser.add_argument("--cnn-epochs", type=int, default=15)
    parser.add_argument("--dims", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--workers", type=int, default=12, help="Parallel image downloads")
    parser.add_argument("--cpu", action="store_true", help="Use CPU even if CUDA is available")
    return parser.parse_args()


def main():
    args = arguments()
    if args.cam_variants < 1:
        raise ValueError("--cam-variants must be positive")
    start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    FIGURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    caps = {"train": args.train_cap, "validation": args.val_cap, "test": args.test_cap}
    dims = sorted(set(args.dims))
    ae_epochs, cnn_epochs = args.ae_epochs, args.cnn_epochs
    if args.quick:
        caps = {"train": 300, "validation": 100, "test": 120}
        dims, ae_epochs, cnn_epochs = [8, 32], 3, 5
    if args.all_images:
        caps = {s: None for s in caps}
    if min(dims) < 1 or min(ae_epochs, cnn_epochs, args.workers) < 1:
        raise ValueError("Dimensions, epochs, and workers must be positive")

    print("\n[1/5] Inspecting CraftSight labels", flush=True)
    revision = resolve_revision(args.revision)
    print(f"Dataset revision: {revision}\nDanger proxy: {' OR '.join(args.hazards)}")
    frames = load_metadata(revision, args.hazards)
    if args.metadata_only:
        print(summarize(frames, None, args.hazards).to_string(index=False))
        return
    selected = sample_metadata(frames, caps, args.seed)
    summary = summarize(frames, selected, args.hazards)
    print(summary.to_string(index=False), flush=True)
    summary.to_csv(RESULTS / "split_summary.csv", index=False)
    for hazard in args.hazards:
        if summary[f"{hazard}_selected_positive"].min() < 10:
            print(f"NOTE: {hazard} has fewer than 10 positives in at least one split; interpret this subgroup cautiously.")

    print("\n[2/5] Downloading and resizing selected images", flush=True)
    images = {}
    for split, df in selected.items():
        print(f"{split}: {len(df)} images", flush=True)
        images[split] = load_images(df, revision, args.workers)
    if args.download_only:
        print("Images cached; run again without --download-only to train.")
        return

    labels = {s: df.danger.to_numpy(dtype=int) for s, df in selected.items()}
    flat = {s: x.reshape(len(x), -1) for s, x in images.items()}
    tr, va, te = "train", "validation", "test"
    probs = {}
    majority = int(labels[tr].mean() > 0.5)
    probs["Majority"] = np.full(len(labels[te]), float(majority))

    print("\n[3/5] Fitting logistic regression and embeddings", flush=True)
    print(f"Training device: {device}; image features: {flat[tr].shape[1]}", flush=True)
    raw = logistic(flat[tr], labels[tr])
    probs["Raw pixels + LR"] = probability(raw, flat[te])
    curve_rows, best = compare_embeddings(flat[tr], labels[tr], flat[va], labels[va], flat[te],
                                          dims, ae_epochs, device, args.seed)
    curve = pd.DataFrame(curve_rows)
    curve.to_csv(RESULTS / "embedding_validation.csv", index=False)
    for method, info in best.items():
        probs[method] = info["test_probability"]
        print(f"  Selected {method}: {info['dim']}D (validation balanced accuracy: {info['validation_balanced_accuracy']:.3f})")

    print("\n[4/5] Training CNN", flush=True)
    cnn, best_epoch = train_cnn(images[tr], labels[tr], images[va], labels[va], cnn_epochs, device, args.seed)
    probs["CNN"] = cnn_probability(cnn, images[te], device)
    print(f"  Selected CNN epoch: {best_epoch}")

    print("\n[5/5] Evaluating held-out images and writing figures", flush=True)
    test = selected[te]
    metrics, groups, context = evaluate(test, probs, args.hazards, CONDITIONS)
    metrics.to_csv(RESULTS / "test_metrics.csv", index=False)
    groups.to_csv(RESULTS / "hazard_recall.csv", index=False)
    context.to_csv(RESULTS / "environment_false_positives.csv", index=False)
    # The detailed prediction table includes source annotations; keep it private locally.
    pred = test.copy()
    for model, p in probs.items():
        pred[f"score_{model}"] = p
        pred[f"prediction_{model}"] = (p >= 0.5).astype(int)
    pred.to_csv(RESULTS / "test_predictions_private.csv", index=False)

    performance_figure(metrics, groups, FIGURES / "01_model_performance.png")
    embedding_figure(curve, FIGURES / "02_embedding_dimensions.png")
    cam_seed = args.seed if args.cam_seed is None else args.cam_seed
    cam_figure(cnn, images[te], test, probs["CNN"], revision, args.hazards, device, cam_seed,
               FIGURES / "03_class_activation_maps.png")
    for offset in range(1, args.cam_variants):
        variant_seed = cam_seed + offset
        cam_figure(cnn, images[te], test, probs["CNN"], revision, args.hazards, device, variant_seed,
                   FIGURES / f"03_class_activation_maps_seed_{variant_seed}.png")
    environment_figure(context, FIGURES / "04_environment_false_positives.png")

    config = {"revision": revision, "hazards": args.hazards, "seed": args.seed, "caps": caps,
              "image_width_height": IMAGE_SIZE, "dimensions": sorted(curve.dimension.unique().astype(int).tolist()),
              "ae_epochs": ae_epochs, "cnn_epochs_limit": cnn_epochs, "cnn_best_epoch": best_epoch,
              "cnn_convolutional_layers": sum(isinstance(layer, torch.nn.Conv2d) for layer in cnn.features),
              "cam_seed": cam_seed, "cam_variants": args.cam_variants,
              "selected_dimensions": {m: v["dim"] for m, v in best.items()}, "device": str(device),
              "quick": args.quick, "elapsed_seconds": round(time.time() - start, 1),
              "versions": {p: importlib.metadata.version(p) for p in
                           ["numpy", "pandas", "scikit-learn", "matplotlib", "Pillow", "torch", "requests"]}}
    (RESULTS / "run_config.json").write_text(json.dumps(config, indent=2))
    print("\nTEST RESULTS")
    print(metrics[["model", "accuracy", "balanced_accuracy", "f1", "danger_recall", "safe_specificity"]].round(3).to_string(index=False))
    print(f"\nFinished in {config['elapsed_seconds'] / 60:.1f} minutes. Review figures/ and results/.")


if __name__ == "__main__":
    main()
