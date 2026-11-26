"""Summarize measured results and analytical architecture trade-offs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    forecast = json.loads((ROOT / "artifacts/forecast/metrics.json").read_text())
    images = json.loads((ROOT / "artifacts/images/metrics.json").read_text())
    sequences = json.loads((ROOT / "artifacts/sequences/metrics.json").read_text())
    print("\n--- What did this run show? ---")
    print("Forecasting: lower MAE is better; compare the held-out test and level-shifted test.")
    for name, scores in forecast.items():
        print(f"  {name:20s} test={scores['test']:.3f} shifted={scores['shifted_test']:.3f}")
    print("Images: higher accuracy is better; shape test patterns are shifted.")
    for task, splits in images.items():
        scores = splits["test"]
        print(f"  {task:20s} CNN={scores['cnn_accuracy']:.3f} "
              f"classical logistic regression="
              f"{scores['classical_logistic_regression_accuracy']:.3f}")
    print("  The globally pooled image CNN discards location; that is useful for shape,")
    print("  but prevents distinguishing otherwise identical left/right patterns.")
    print("Sequence order: higher accuracy is better; the classical mean-feature")
    print("logistic-regression baseline discards order (it is not a neural architecture).")
    for split in ("test", "long_test"):
        scores = sequences[split]
        print(f"  {split:20s} vanilla RNN={scores['rnn']:.3f} LSTM={scores['lstm']:.3f} "
              f"Transformer={scores['transformer']:.3f} "
              f"classical mean-feature logistic="
              f"{scores['classical_mean_feature_logistic_regression']:.3f}")
    print("  Longer sequences are out of distribution; Transformer position embeddings")
    print("  for positions beyond the training length were never trained.")
    print("Attention cost illustration (attention score entries per head, not a benchmark):")
    for length in (24, 96, 384):
        print(f"  sequence length {length:3d}: {length * length:6d} entries")
    print("An LSTM is a gated RNN: it maintains hidden and cell states with gates that")
    print("help preserve useful information. It still processes steps sequentially and")
    print("can struggle with long contexts; the vanilla RNN is the ungated baseline here.")


if __name__ == "__main__":
    main()
