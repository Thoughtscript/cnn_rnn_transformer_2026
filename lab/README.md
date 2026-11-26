# Neural networks and supervised learning lab

This lab generates labeled synthetic data, trains models, saves their artifacts, and summarizes the results. It follows the staged Docker layout of the [supervised learning lab](https://github.com/Thoughtscript/supervised_learning_2026). It runs on CPU; no account, GPU, external dataset, or cloud service is required.

## Run

From this directory:

```bash
docker compose up --build
```

The `data`, `train`, and `concepts` services run in order; an error stops dependent stages. The directory is mounted so generated outputs persist on the host. Running again **overwrites** the lab's generated CSVs, checkpoints, and metrics. They are git-ignored.

Alternatively, with Python 3.11 or 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python common/generate_data.py
python train_all.py
python concepts/run_all.py
python -m unittest discover -s tests
```

Run commands from `lab/`. For an interactive container, use `docker compose run --rm shell`. To rerun just training after generating the data, use `docker compose run --rm --no-deps train`. The first image build downloads PyTorch and can take a while.

## Layout

| Path | Purpose |
|---|---|
| `common/generate_data.py` | Generate fixed-seed time-series, image, and sequence CSVs |
| `common/models.py` | Vanilla RNN and LSTM sequence models, CNNs, and Transformers |
| `train_all.py` | Train models, select neural checkpoints on validation loss, save results |
| `concepts/run_all.py` | Print comparisons and an attention-cost illustration |
| `data/` | Generated `sales.csv`, `images.csv`, and `sequences.csv` |
| `artifacts/forecast/` | Forecast checkpoints, baseline models, ensemble definition, predictions, and MAE |
| `artifacts/images/` | Image classifiers, predictions, and accuracy |
| `artifacts/sequences/` | Sequence classifiers, predictions, and accuracy |
| `tests/` | Checks for chronological windows, drift, sequence labels, and the position limitation |

PyTorch checkpoints contain the model name and state dictionary; forecast checkpoints also contain window size and training-only normalization statistics. The matching classes are in `common/models.py`. Scikit-learn models use joblib. Only load checkpoint/joblib files from trusted sources.

## Experiment 1: time-series forecasting

The input is the previous **24 observations** and the label is the next value. The same chronological splits are used for every model: training target indices 24–719, validation 720–959, and test 960–1199. Histories can cross a split boundary because earlier observations would already be known at prediction time. As each test observation becomes available, it can be used as history for the next one: this is **one-step-ahead**, not a 240-step forecast made all at once.

The series combines a trend, periodic signals, and noise. The `shifted_test` adds 2.5 to observations from the start of the test period; its history initially contains unshifted values, then gradually reflects the shift. It is an intentionally difficult distribution shift, not a separate training set. Models and normalizers are fit on training data only; the fixed neural training procedure selects the lowest-validation-loss epoch. Test and shifted-test MAE are reported in original units. Compare the metrics and predictions rather than assuming a particular winner; a single synthetic series cannot establish a universal ranking.

| Model | Inductive bias / where it can help | Limit illustrated or important to remember |
|---|---|---|---|---|
| **Vanilla RNN** | Reuses a hidden state as it reads a sequence; useful when temporal order matters and streaming is useful | Steps are sequential, and vanishing gradients can make long-range dependencies hard to learn. This ungated baseline uses a tanh recurrent cell. |
| **LSTM (a species of RNN)** | Uses input, forget, and output gates plus a cell state to help preserve useful information over time; a gated comparison to the vanilla RNN | Still processes steps sequentially, costs more per step than a vanilla RNN, and does not guarantee learning long-range dependencies. This short-window test does not measure the vanishing-gradient problem directly. |
| **1D CNN** | Shared local filters detect short-term patterns, and time positions can be processed in parallel | Each convolution sees a local neighborhood; covering distant relationships requires enough layers or another design. This model has a fixed input window. |
| **Transformer** | Self-attention can relate all positions in a window in parallel; position embeddings supply order | Standard full attention has a quadratic number of pairwise scores. This small fixed-window model is not a large language model and does not demonstrate long-context superiority. |
| **Linear regression** | A fast, interpretable weighted combination of lagged values; strong when the relationship is approximately linear | Cannot express nonlinear relationships without engineered features. |
| **Random forest** | Many independently randomized trees averaged together; captures nonlinear interactions without scaling | Tree predictions typically do not extrapolate beyond training target ranges, making a sustained level shift challenging. |
| **Gradient boosting** | Trees are added sequentially to correct prior errors; can model nonlinear lag interactions | Like other tree-based models, extrapolation is limited, and hyperparameters matter. |
| **Neural ensemble** | Equal average of the three neural predictions; a simple way to combine different errors | Not guaranteed to improve on its members; it costs more to train and serve. No weights are fitted on the test set. |

The report also prints `length²` attention-score counts per head. These are analytical counts, **not** measured runtime or memory; efficient attention variants can change the scaling. The Transformer uses learned position embeddings and a flattened output head, so it is intentionally restricted to the trained 24-step window.

## Experiment 2: spatial patterns and a CNN limitation

Images are 16×16 with a vertical or horizontal line. Shape training and validation use near-center lines; the test set moves them toward the upper-left. A CNN learns local shared filters and uses global average pooling, while a **classical, non-neural logistic-regression baseline** sees the flattened pixel values. Logistic regression is still a machine-learning model; it is not a neural-network architecture. Compare validation and shifted-test accuracy in `artifacts/images/metrics.json`. This tests translation on a toy distribution, not image recognition in general.

The second task labels the same vertical line **left vs. right**. Here the CNN's global average pooling removes the very location information the label requires. Because every line stays away from image edges, translated examples have the same pooled representation; the balanced test set exposes this limitation. The classical logistic-regression baseline can use absolute pixel positions. The position examples intentionally reuse the same small set of images across splits: this is a controlled demonstration of an architectural invariance, **not** evidence of generalization to new images. A CNN with a position-aware head or coordinates could solve this task.

## Experiment 3: sequence order and longer inputs

Each sequence contains a positive and a negative marker amid small random noise. The label is whether the positive marker comes first. The training, validation, and ordinary test sequences have 16 positions; a separate `long_test` has 32. Each split has independently generated, balanced examples. This experiment compares an ungated vanilla RNN with an LSTM, which is a gated RNN with a cell state, and a Transformer. Both recurrent models update state in order; the Transformer uses learned position embeddings and attention. A **classical, non-neural logistic-regression baseline** uses only the sequence **mean** (one scalar feature): swapping the markers leaves that feature unchanged, so the baseline intentionally discards order. Logistic regression on position-aware features could also solve this toy task, so this is not a comparison against every possible classical model.

Compare test and long-test accuracy in `artifacts/sequences/metrics.json`. Longer sequences are out of distribution for both neural models. In particular, the order Transformer's learned position embeddings for positions 17–32 never receive training, so this demonstrates a limitation of this setup, **not** an inherent inability of all Transformers to handle long sequences. The test is not a controlled measurement of memory alone: positions, sequence length, and the number of noise values all change. `sequences.csv` stores a length and 32 value columns; unused columns are empty.

**RNN family and vanishing gradients:** a recurrent neural network (RNN) is a broad family of models that updates state as it reads an ordered sequence. A vanilla RNN uses a basic recurrent cell; LSTM and GRU are gated RNN variants. LSTM maintains a cell state and uses gates to control what information is retained, forgotten, and exposed. During backpropagation through time, gradients can shrink across many recurrent steps, making distant events hard to learn from. LSTM gates can help preserve useful gradients, but do not guarantee they will not vanish. CNNs and Transformers can also experience vanishing gradients; residual connections and other design choices can help. The long-sequence accuracy comparison above does **not** measure gradients or establish that vanishing gradients caused any accuracy change.

## Connections to supervised learning

These architectures can learn from labeled examples. They describe **how a neural network processes inputs**, whereas the topics below are model families, prediction tasks, or ways to combine models. An LSTM is not separate from the RNN family: it is one kind of RNN, alongside vanilla RNNs and GRUs. **RNNs (including LSTMs), CNNs, and Transformers are compatible with every topic listed below; none is intrinsically incompatible.** Compatibility does not mean they are the same algorithm: some pairings require separate models to be combined.

### Compatibility matrix

| Supervised-learning topic | Vanilla RNN | LSTM (RNN) | CNN | Transformer |
|---|---|---|---|---|
| **XGBoost** | **Compatible — combine:** train on vanilla RNN hidden-state features, or ensemble predictions. | **Compatible — combine:** train on LSTM hidden-state features, or ensemble predictions. | **Compatible — combine:** train on CNN features, or ensemble predictions. | **Compatible — combine:** train on Transformer embeddings, or ensemble predictions. |
| **Random forest** | **Compatible — combine:** train a forest on vanilla RNN features, or ensemble predictions. | **Compatible — combine:** train a forest on LSTM features, or ensemble predictions. | **Compatible — combine:** train a forest on CNN features, or ensemble predictions. | **Compatible — combine:** train a forest on Transformer embeddings, or ensemble predictions. |
| **Gradient boosting** | **Compatible — combine:** train boosted trees on vanilla RNN features, or ensemble predictions. | **Compatible — combine:** train boosted trees on LSTM features, or ensemble predictions. | **Compatible — combine:** train boosted trees on CNN features, or ensemble predictions. | **Compatible — combine:** train boosted trees on Transformer embeddings, or ensemble predictions. |
| **Linear regression** | **Compatible — direct:** predict a continuous value with a linear output head on recurrent features. | **Compatible — direct:** predict a continuous value with a linear output head on LSTM features. | **Compatible — direct:** predict a continuous value with a linear output head on convolutional features. | **Compatible — direct:** predict a continuous value with a linear output head on Transformer features. |
| **Logistic regression** | **Compatible — direct:** classify from a linear head on recurrent features. | **Compatible — direct:** classify from a linear head on LSTM features. | **Compatible — direct:** classify from a linear head on convolutional features. | **Compatible — direct:** classify from a linear head on Transformer features. |
| **Ensemble learning** | **Compatible — combine:** average or stack vanilla RNN predictions with other models. | **Compatible — combine:** average or stack LSTM predictions with other models. | **Compatible — combine:** average or stack CNN predictions with other models. | **Compatible — combine:** average or stack Transformer predictions with other models. |
| **Time-series forecasting** | **Compatible — direct:** use ordered observations and recurrent state to predict future values. | **Compatible — direct:** use ordered observations, gates, and cell state to predict future values. | **Compatible — direct:** use 1D convolutions over a history window to predict future values. | **Compatible — direct:** use attention over a history window to predict future values. |

**Direct** means the architecture itself can perform the task with a suitable output head and loss. A linear or logistic head operates on the network's learned features; the **whole network is not necessarily linear** in its original inputs. A separate linear or logistic regression model can instead be trained on extracted features.

**Combine** means separate models cooperate; an RNN, CNN, or Transformer is not itself an XGBoost model, random forest, or boosted-tree algorithm. For example, train a neural feature extractor, then train a tree model on its features; or train models independently and average their predictions. These hybrids are possible applications, **not implemented in this lab**. Fit feature extraction, downstream models, and any ensemble weights without using held-out test labels.

### What this lab actually runs

- **Forecasting:** vanilla RNN, LSTM, CNN, and Transformer use linear output heads and mean squared error; separate linear regression, random forest, and gradient-boosting baselines use the same lag windows. Compare vanilla RNN and LSTM MAE directly; the neural ensemble averages the RNN, CNN, and Transformer forecasts.
- **Classification:** the image CNN and sequence vanilla RNN/LSTM/Transformer use linear heads with softmax cross-entropy. Separate classical, non-neural logistic-regression models classify flattened image pixels or the sequence mean; these are ML baselines, not neural-network architectures.
- **XGBoost:** not installed or trained here. It is an optimized gradient-boosted tree implementation; see the reference lab for an example. Random forests average randomized trees, while gradient boosting adds trees sequentially.

## Try it

1. Compare validation, test, and shifted-test MAE in `artifacts/forecast/metrics.json`. Plot `predictions.csv` and inspect the first few shifted predictions versus later ones.
2. Compare shape and position accuracies. Why does translation invariance help one label and hurt the other?
3. Compare 16- and 32-position sequence results. What information does the mean baseline discard, and why is the long test harder?
4. Increase the forecasting window and adjust the generated data/split boundaries if needed. Observe training cost, but do not interpret a single run as a reliable benchmark.
5. Change the shift size or noise in `common/generate_data.py`, regenerate everything, and compare. The lab is a starting point for exploring data drift, leakage, underfitting, and overfitting—not a production evaluation.
