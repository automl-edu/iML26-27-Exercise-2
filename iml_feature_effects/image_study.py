"""Train and evaluate CNNs on Fashion-MNIST and MNIST."""

import csv
import json
from copy import deepcopy

import torch
from torch.nn import functional as F

from .data import TEST_IMAGES_PER_CLASS, TEST_SEED, read_split, sample_by_class, tensors
from .models import make_cnn


SEEDS = (42, 17, 73)
CHECKPOINTS = ("underfit", "best_validation", "final")
BATCH_SIZE = 128


def write_rows(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate(model, split):
    model.eval()
    x, y = split
    loss, correct = 0.0, 0
    for images, labels in zip(x.split(BATCH_SIZE), y.split(BATCH_SIZE)):
        logits = model(images)
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
    return loss / len(y), correct / len(y)


def train_epoch(model, train, optimizer, rng):
    model.train()
    images, labels = train
    loss_sum, correct = 0.0, 0
    order = torch.randperm(len(labels), generator=rng)
    for indices in order.split(BATCH_SIZE):
        batch = images[indices].contiguous(memory_format=torch.channels_last)
        targets = labels[indices]
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(targets)
        correct += (logits.argmax(dim=1) == targets).sum().item()
    return loss_sum / len(labels), correct / len(labels)


def save_checkpoint(model, directory, tag):
    temporary = directory / f"{tag}.tmp"
    torch.save(model.state_dict(), temporary)
    temporary.replace(directory / f"{tag}.pt")


def train_run(dataset, seed, epochs, output_dir):
    directory = output_dir / dataset / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    images, labels = read_split(dataset, "train")
    test_images, test_labels = read_split(dataset, "t10k")
    # Each class contributes 80 training and 20 validation images.
    sampled = sample_by_class(labels, 100, seed)
    train_ids = sampled[:, :80].ravel()
    validation_ids = sampled[:, 80:].ravel()
    # The official test subset is the same for every training seed.
    test_ids = sample_by_class(test_labels, TEST_IMAGES_PER_CLASS, TEST_SEED).ravel()
    train = tensors(images, labels, train_ids)
    validation = tensors(images, labels, validation_ids)
    test = tensors(test_images, test_labels, test_ids)
    split_ids = {"train": train_ids.tolist(), "validation": validation_ids.tolist(), "test": test_ids.tolist()}
    (directory / "split_indices.json").write_text(json.dumps(split_ids))
    history = []
    metrics = []

    for tag, limit, decay in [("underfit", 2, 1e-3), ("final", epochs, 0.0)]:
        torch.manual_seed(seed)
        order_rng = torch.Generator().manual_seed(seed)
        model = make_cnn(tag)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=decay)
        best_loss = float("inf")
        best_weights = None
        for epoch in range(1, limit + 1):
            train_loss, train_acc = train_epoch(model, train, optimizer, order_rng)
            val_loss, val_acc = evaluate(model, validation)
            history.append({
                "model": tag, "epoch": epoch, "train_loss": train_loss,
                "train_accuracy": train_acc, "validation_loss": val_loss,
                "validation_accuracy": val_acc,
            })
            if tag == "final" and val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_weights = deepcopy(model.state_dict())
            if epoch == limit or (tag == "final" and epoch % 20 == 0):
                print(f"{dataset} seed {seed} {tag} epoch {epoch}: validation loss {val_loss:.4f}", flush=True)
        save_checkpoint(model, directory, tag)
        checkpoints = [(tag, limit)]
        if best_weights is not None:
            # Compare the best and last epochs of the same training run.
            model.load_state_dict(best_weights)
            save_checkpoint(model, directory, "best_validation")
            checkpoints.insert(0, ("best_validation", best_epoch))
        for checkpoint, epoch in checkpoints:
            model.load_state_dict(torch.load(directory / f"{checkpoint}.pt", weights_only=True))
            row = {"dataset": dataset, "seed": seed, "checkpoint": checkpoint, "epoch": epoch}
            for split, values in [("train", train), ("validation", validation), ("test", test)]:
                loss, accuracy = evaluate(model, values)
                row.update({f"{split}_loss": loss, f"{split}_accuracy": accuracy})
            metrics.append(row)

    write_rows(directory / "history.csv", history)
    write_rows(directory / "metrics.csv", metrics)
    print(f"{dataset} seed {seed} complete", flush=True)
