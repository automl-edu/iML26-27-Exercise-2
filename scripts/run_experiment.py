"""Reproduce the models, metrics, and plots for iML Exercise 2."""

import argparse
from pathlib import Path

import torch

from iml_feature_effects.data import CLASSES
from iml_feature_effects.evaluate import run_experiment
from iml_feature_effects.image_analysis import save_analysis
from iml_feature_effects.image_study import SEEDS, train_run


def main():
    datasets = [*CLASSES, "concrete"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=datasets, default=datasets)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--reuse-checkpoints", action="store_true", help="Reuse existing image checkpoints.")
    args = parser.parse_args()

    for dataset in args.datasets:
        if dataset == "concrete":
            torch.set_num_threads(2)
            run_experiment(args.output_dir / "concrete")
        else:
            torch.set_num_threads(4)
            image_output = args.output_dir / "images"
            if not args.reuse_checkpoints:
                for seed in SEEDS:
                    train_run(dataset, seed, 80, image_output)
            save_analysis(dataset, image_output)


if __name__ == "__main__":
    main()
