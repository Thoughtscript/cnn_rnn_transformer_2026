"""Train all experiments and write their models, predictions, and metrics."""
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error

from common.models import (CNNForecast, ImageCNN, LSTMForecast, LSTMOrder, TransformerForecast,
                           TransformerOrder, VanillaRNNForecast, VanillaRNNOrder)
from common.training import fit, predict

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
WINDOW = 24
TRAIN_END = 720
TEST_START = 960


def windows(series, start, end, window=WINDOW):
    """Make next-step examples by target index; histories may cross split boundaries."""
    indices = np.arange(start, end)
    if start < window or end > len(series) or start >= end:
        raise ValueError("Invalid target range for the requested window")
    return np.stack([series[i - window:i] for i in indices]), series[indices]


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def forecast():
    raw = np.genfromtxt(DATA / "sales.csv", delimiter=",", names=True)
    series, shifted = raw["value"], raw["shifted_value"]
    mean, std = float(series[:TRAIN_END].mean()), float(series[:TRAIN_END].std())
    train_x, train_y = windows(series, WINDOW, TRAIN_END)
    val_x, val_y = windows(series, TRAIN_END, TEST_START)
    test_x, test_y = windows(series, TEST_START, len(series))
    drift_x, drift_y = windows(shifted, TEST_START, len(shifted))
    x = {"validation": val_x, "test": test_x, "shifted_test": drift_x}
    y = {"validation": val_y, "test": test_y, "shifted_test": drift_y}
    predictions = {}
    metrics = {}
    folder = ARTIFACTS / "forecast"
    folder.mkdir(parents=True, exist_ok=True)

    baselines = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                               random_state=42, n_jobs=1),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }
    for name, model in baselines.items():
        model.fit(train_x, train_y)
        predictions[name] = {split: model.predict(values) for split, values in x.items()}
        joblib.dump(model, folder / f"{name}.joblib")

    builders = {"rnn": lambda: VanillaRNNForecast(), "lstm": lambda: LSTMForecast(),
                "cnn": lambda: CNNForecast(WINDOW),
                "transformer": lambda: TransformerForecast(WINDOW)}
    for name, builder in builders.items():
        torch.manual_seed(42)
        model = builder()
        fit(model, ((train_x - mean) / std)[..., None], (train_y - mean) / std,
            ((val_x - mean) / std)[..., None], (val_y - mean) / std)
        predictions[name] = {
            split: predict(model, ((values - mean) / std)[..., None]) * std + mean
            for split, values in x.items()
        }
        torch.save({"model": name, "window": WINDOW, "mean": mean, "std": std,
                    "state_dict": model.state_dict()}, folder / f"{name}.pt")

    members = ("rnn", "cnn", "transformer")
    predictions["neural_ensemble"] = {
        split: np.mean([predictions[name][split] for name in members], axis=0)
        for split in x
    }
    save_json(folder / "ensemble.json", {"members": list(members), "weights": [1 / 3] * 3})
    for name, result in predictions.items():
        metrics[name] = {split: float(mean_absolute_error(y[split], result[split]))
                         for split in x}
    save_json(folder / "metrics.json", metrics)
    with (folder / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "target_time", "actual", *predictions])
        for split in x:
            start = TRAIN_END if split == "validation" else TEST_START
            for i, actual in enumerate(y[split]):
                writer.writerow([split, start + i, actual,
                                 *[predictions[name][split][i] for name in predictions]])
    print("Forecast MAE:", json.dumps(metrics, indent=2))


def load_images():
    groups = {}
    with (DATA / "images.csv").open(newline="") as handle:
        for row in csv.reader(handle):
            if row[0] == "task":
                continue
            key = (row[0], row[1])
            groups.setdefault(key, ([], []))
            groups[key][0].append(np.asarray(row[3:], dtype=np.float32).reshape(1, 16, 16))
            groups[key][1].append(int(row[2]))
    return {key: (np.stack(images), np.asarray(labels))
            for key, (images, labels) in groups.items()}


def images():
    groups = load_images()
    folder = ARTIFACTS / "images"
    folder.mkdir(parents=True, exist_ok=True)
    metrics = {}
    with (folder / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "split", "example", "actual", "cnn",
                         "classical_logistic_regression"])
        for task in ("shape", "position"):
            train_x, train_y = groups[task, "train"]
            val_x, val_y = groups[task, "validation"]
            torch.manual_seed(42)
            cnn = fit(ImageCNN(), train_x, train_y, val_x, val_y, classification=True,
                      epochs=30)
            logistic = LogisticRegression(max_iter=1000, random_state=42)
            logistic.fit(train_x.reshape(len(train_x), -1), train_y)
            torch.save({"model": "image_cnn", "task": task, "state_dict": cnn.state_dict()},
                       folder / f"{task}_cnn.pt")
            joblib.dump(logistic, folder / f"{task}_classical_logistic_regression.joblib")
            metrics[task] = {}
            for split in ("validation", "test"):
                features, labels = groups[task, split]
                cnn_pred = predict(cnn, features).argmax(axis=1)
                logistic_pred = logistic.predict(features.reshape(len(features), -1))
                metrics[task][split] = {
                    "cnn_accuracy": float(accuracy_score(labels, cnn_pred)),
                    "classical_logistic_regression_accuracy": float(
                        accuracy_score(labels, logistic_pred)),
                }
                for i, label in enumerate(labels):
                    writer.writerow([task, split, i, label, cnn_pred[i], logistic_pred[i]])
    save_json(folder / "metrics.json", metrics)
    print("Image accuracy:", json.dumps(metrics, indent=2))


def sequences():
    groups = {}
    with (DATA / "sequences.csv").open(newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for split, label, length, *values in reader:
            groups.setdefault(split, ([], []))
            groups[split][0].append(np.asarray(values[:int(length)], dtype=np.float32)[:, None])
            groups[split][1].append(int(label))
    groups = {split: (np.stack(x), np.asarray(y)) for split, (x, y) in groups.items()}
    train_x, train_y = groups["train"]
    val_x, val_y = groups["validation"]
    folder = ARTIFACTS / "sequences"
    folder.mkdir(parents=True, exist_ok=True)
    models = {}
    for name, builder in (("rnn", VanillaRNNOrder), ("lstm", LSTMOrder),
                          ("transformer", TransformerOrder)):
        torch.manual_seed(42)
        model = fit(builder(), train_x, train_y, val_x, val_y, classification=True,
                    epochs=30)
        models[name] = model
        torch.save({"model": name + "_order", "state_dict": model.state_dict()},
                   folder / f"{name}.pt")
    # The mean discards order and is a single fixed-size feature even for longer sequences.
    baseline = LogisticRegression(random_state=42)
    baseline.fit(train_x.mean(axis=1), train_y)
    joblib.dump(baseline, folder / "classical_mean_feature_logistic_regression.joblib")
    metrics = {}
    with (folder / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "example", "actual", *models,
                         "classical_mean_feature_logistic_regression"])
        for split in ("validation", "test", "long_test"):
            x, y = groups[split]
            preds = {name: predict(model, x).argmax(axis=1) for name, model in models.items()}
            preds["classical_mean_feature_logistic_regression"] = baseline.predict(
                x.mean(axis=1))
            metrics[split] = {name: float(accuracy_score(y, pred))
                              for name, pred in preds.items()}
            for i, label in enumerate(y):
                writer.writerow([split, i, label, *[pred[i] for pred in preds.values()]])
    save_json(folder / "metrics.json", metrics)
    print("Sequence order accuracy:", json.dumps(metrics, indent=2))


def main():
    torch.set_num_threads(1)
    forecast()
    images()
    sequences()


if __name__ == "__main__":
    main()
