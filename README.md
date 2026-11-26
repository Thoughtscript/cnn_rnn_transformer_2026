# cnn_rnn_transformer_2026

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-orange)
![NumPy](https://img.shields.io/badge/NumPy-1.26-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![joblib](https://img.shields.io/badge/joblib-1.3-green)

> *AI generated this small example using [supervised_learning_2026](https://github.com/Thoughtscript/supervised_learning_2026) as a baseline guide.*

Compare a vanilla RNN baseline with an LSTM (a gated species of RNN), alongside a CNN and a Transformer, on synthetic forecasting, image, and sequence-order tasks. Explore how their assumptions help or hurt.

```bash
cd lab
docker compose up --build
```

Generated data, model checkpoints, predictions, and metrics are written under `lab/data/` and `lab/artifacts/` on the host. See the [lab guide](lab/README.md) for experiments, limitations, and a local Python alternative.

## Resources and Links

1. https://medium.com/@smith.emily2584/cnn-vs-rnn-vs-lstm-vs-transformer-a-comprehensive-comparison-b0eb9fdad4ce