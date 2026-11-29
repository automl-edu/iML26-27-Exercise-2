"""Compare occlusion maps and summarize image results."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .data import CLASSES, TEST_IMAGES_PER_CLASS, read_split, tensors
from .effects import BASELINES, PATCHES, occlude, occlusion_image, patch_agreement
from .image_study import CHECKPOINTS, SEEDS
from .models import make_cnn


IMAGES_PER_CLASS = 12
PAIR_NAMES = {
    ("underfit", "best_validation"): "Underfit vs. best",
    ("underfit", "final"): "Underfit vs. final",
    ("best_validation", "final"): "Best vs. final",
}
OUTCOMES = ("both incorrect", "mixed correctness", "both correct")


def comparison_rows(dataset, seed, image_ids, labels, output):
    class_names = CLASSES[dataset]
    for (first, second), comparison in PAIR_NAMES.items():
        first_result, second_result = output[first], output[second]
        for baseline in BASELINES:
            for i, (image_id, label) in enumerate(zip(image_ids, labels)):
                first_effect = first_result[baseline][i, :, 0]
                second_effect = second_result[baseline][i, :, 0]
                first_prediction = first_result["predictions"][i]
                second_prediction = second_result["predictions"][i]
                correct_count = int(first_prediction == label) + int(second_prediction == label)
                cosine, overlap = patch_agreement(first_effect, second_effect)
                yield {
                    "dataset": dataset, "seed": seed, "image_id": int(image_id),
                    "class": class_names[label], "baseline": baseline, "comparison": comparison,
                    "correctness": OUTCOMES[correct_count],
                    "first_prediction": class_names[first_prediction],
                    "second_prediction": class_names[second_prediction],
                    "cosine_similarity": cosine, "top_patch_iou": overlap,
                    "mean_absolute_change": float(np.mean(np.abs(first_effect - second_effect))),
                    "mean_abs_effect_first": float(np.mean(np.abs(first_effect))),
                    "mean_abs_effect_second": float(np.mean(np.abs(second_effect))),
                }


def example_rows(dataset, seed, image_ids, images, labels, outputs, rows, directory):
    early, late = outputs["best_validation"], outputs["final"]
    both_correct = np.flatnonzero((early["predictions"] == labels) & (late["predictions"] == labels))
    wrong = np.flatnonzero(late["predictions"] != labels)
    matched = {
        row["image_id"]: row["cosine_similarity"] for row in rows
        if row["baseline"] == "gray" and row["comparison"] == "Best vs. final"
    }
    examples = []
    similarities = np.array([matched[image_ids[i]] for i in both_correct])
    if np.isfinite(similarities).any():
        # Pick an example near the median similarity rather than the best-looking map.
        distances = np.abs(similarities - np.nanmedian(similarities))
        index = both_correct[np.nanargmin(distances)]
        examples.append(("Typical jointly correct example", int(index)))
    if wrong.size:
        examples.append(("Most confident final-model mistake", int(wrong[late["scores"][wrong, 1].argmax()])))
    figures = []
    for title, i in examples:
        y = labels[i]
        predicted = late["predictions"][i]
        panels = [
            ("Underfit · true class", outputs["underfit"]["gray"][i, :, 0]),
            ("Best · true class", early["gray"][i, :, 0]),
            ("Final · true class", late["gray"][i, :, 0]),
        ]
        if predicted != y:
            panels.append(("Final · predicted class", late["gray"][i, :, 1]))
        maps = [(name, occlusion_image(values)) for name, values in panels]
        scale = max(0.001, max(np.abs(heat).max() for _, heat in maps))
        n_panels = len(maps) + 1
        fig, axes = plt.subplots(1, n_panels, figsize=(2.55 * n_panels, 3.15), layout="constrained")
        fig.suptitle(f"{dataset} · {title}")
        axes[0].imshow(images[i, 0], vmin=0, vmax=255, cmap="gray", interpolation="nearest")
        axes[0].set_title(f"True · {CLASSES[dataset][y]}\nFinal · {CLASSES[dataset][predicted]} ({late['scores'][i, 1]:.1%})",
                          fontsize=10)
        for axis, (name, heat) in zip(axes[1:], maps):
            image = axis.imshow(heat, cmap="RdBu_r", vmin=-scale, vmax=scale, interpolation="nearest")
            axis.set_title(name, fontsize=10)
        for axis in axes:
            axis.set_axis_off()
        fig.colorbar(image, ax=list(axes[1:]), label="Drop in target probability", shrink=0.75)
        kind = "correct" if predicted == y else "mistake"
        fig.savefig(directory / f"{kind}_example.png", dpi=150)
        plt.close(fig)
        figures.append({
            "dataset": dataset, "seed": seed, "kind": kind, "image_id": int(image_ids[i]),
            "true_class": CLASSES[dataset][y], "best_prediction": CLASSES[dataset][early["predictions"][i]],
            "final_prediction": CLASSES[dataset][predicted], "final_confidence": late["scores"][i, 1],
            "best_true_probability": early["scores"][i, 0], "final_true_probability": late["scores"][i, 0],
            "best_final_gray_cosine": matched[image_ids[i]],
        })
    return figures


def plot_learning(dataset, histories, scores, directory):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for color, (seed, track) in zip(("#00796b", "#4b58ac", "#bc6137"), histories.groupby("seed", sort=False)):
        long_run = track[track.model == "final"]
        best = scores[(scores.seed == seed) & (scores.checkpoint == "best_validation")].iloc[0]
        for axis, metric, title in zip(axes, ("train_loss", "validation_loss"), ("Training", "Validation")):
            axis.plot(long_run.epoch, long_run[metric], color=color, label=f"Seed {seed}", linewidth=1.2)
            selected = long_run[long_run.epoch == best.epoch].iloc[0]
            axis.scatter(selected.epoch, selected[metric], color=color, s=22, zorder=5)
            axis.set(xlabel="Epoch", ylabel="Cross-entropy", title=title)
            axis.grid(alpha=0.2)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{dataset} · Long CNN run (dots show best validation checkpoints)")
    fig.savefig(directory / "learning_curves.png", dpi=150)
    plt.close(fig)


def analyze_dataset(dataset, output_dir):
    raw_images, raw_labels = read_split(dataset, "t10k")
    comparisons, examples, histories, scores = [], [], [], []
    for seed in SEEDS:
        directory = output_dir / dataset / f"seed_{seed}"
        ids = np.array(json.loads((directory / "split_indices.json").read_text())["test"])
        # Test indices are saved in class order by the training script.
        ids_by_class = ids.reshape(len(CLASSES[dataset]), TEST_IMAGES_PER_CLASS)
        image_ids = ids_by_class[:, :IMAGES_PER_CLASS].ravel()
        images, labels = tensors(raw_images, raw_labels, image_ids)
        output = {}
        for tag in CHECKPOINTS:
            model = make_cnn(tag)
            model.load_state_dict(torch.load(directory / f"{tag}.pt", weights_only=True))
            output[tag] = occlude(model.eval(), images, labels)
        np.savez_compressed(
            directory / "occlusion.npz", image_ids=image_ids, labels=labels.numpy(), patch_positions=PATCHES,
            **{f"{tag}_{key}": value for tag, values in output.items() for key, value in values.items()},
        )
        rows = list(comparison_rows(dataset, seed, image_ids, labels.numpy(), output))
        comparisons.extend(rows)
        if seed == SEEDS[0]:
            examples.extend(example_rows(
                dataset, seed, image_ids, raw_images[image_ids], labels.numpy(), output, rows, directory.parent
            ))
        histories.append(pd.read_csv(directory / "history.csv").assign(seed=seed))
        scores.append(pd.read_csv(directory / "metrics.csv"))
        print(f"{dataset} seed {seed}: explained {len(image_ids)} shared test images", flush=True)
    metrics = pd.concat(scores, ignore_index=True)
    plot_learning(dataset, pd.concat(histories, ignore_index=True), metrics, output_dir / dataset)
    return pd.DataFrame(comparisons), pd.DataFrame(examples), metrics


def save_analysis(dataset, output_dir):
    comparisons, examples, scores = analyze_dataset(dataset, output_dir)
    directory = output_dir / dataset
    comparisons.to_csv(directory / "occlusion_comparisons.csv", index=False)
    examples.to_csv(directory / "examples.csv", index=False)
    scores.to_csv(directory / "checkpoint_metrics.csv", index=False)
    groups = ["baseline", "comparison", "seed"]
    for suffix, columns in [("all", groups), ("by_correctness", [*groups, "correctness"])]:
        summary = comparisons.groupby(columns).agg(
            image_runs=("image_id", "size"), valid_pairs=("cosine_similarity", "count"),
            mean_cosine=("cosine_similarity", "mean"),
            mean_patch_iou=("top_patch_iou", "mean"),
            mean_absolute_change=("mean_absolute_change", "mean"),
            mean_abs_effect_first=("mean_abs_effect_first", "mean"),
            mean_abs_effect_second=("mean_abs_effect_second", "mean"),
        )
        summary.to_csv(directory / f"occlusion_summary_{suffix}.csv")
