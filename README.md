# Federated RLHF v2: federated, privacy-preserving reward models

Problem statement C7: align LLMs with human feedback without storing that feedback centrally.
This project trains three reward models on real UltraFeedback preference data and compares them:

| Model | How it is trained | Raw feedback leaves the user? |
|---|---|---|
| **Centralized** | all pairs pooled on one server | yes (baseline) |
| **Federated** | 5 clients train locally, the server averages their weights (FedAvg) | no |
| **Federated + DP** | same, plus differential privacy inside each client (DP-SGD) | no, and every update is noised |

A demo app then has Qwen2.5-0.5B-Instruct write 4 answers to a question, and shows which answer each
reward model picks, next to the measured accuracy table.

This version does not run DPO: the models rank answers, they don't change the chatbot. That is a
deliberate scope cut, and DPO can be added later as its own module.

## Layout

```
fedrlhf/                 the project package
  config.py              every setting in one place
  data.py                load, clean and split UltraFeedback; shard across clients
  encoding.py            (prompt, answer) -> DistilBERT input ids; shared with the app
  model.py               reward model, Bradley-Terry loss, scoring, loading saved models
  training.py            normal mini-batch training
  privacy.py             DP-SGD (per-pair clipping + Gaussian noise) and the epsilon accountant
  federated.py           Client, Server, FedAvg and the round loop
  evaluation.py          pairwise accuracy and baselines
  plots.py               training curves and the privacy-vs-accuracy chart
  pipeline.py            the whole experiment, one method per step
notebooks/
  train_reward_models.ipynb   Colab notebook (generated from the package)
scripts/
  train.py               run the experiment from the command line
  build_notebook.py      regenerate the notebook after changing fedrlhf/
app/app.py               the demo UI (Gradio)
tests/                   31 unit tests, run in seconds with no downloads
artifacts/               unzip the Colab output here (not in git)
```

## Setup

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   or   source .venv/bin/activate
pip install -r requirements.txt
```

## Train (Colab, about 40 minutes)

1. Upload `notebooks/train_reward_models.ipynb` to Google Colab (File → Upload notebook).
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → Run all. `artifacts.zip` downloads at the end.
4. Unzip it into `artifacts/`.

The notebook is self-contained: it writes the `fedrlhf` package files itself, then runs one cell per step,
so the repo doesn't need to be public. The zip holds `centralized.pt`, `federated.pt`, `federated_dp.pt`
(fp16), `base/` (tokenizer + config), `results.json`, `training_curves.png` and `privacy_vs_accuracy.png`.

On a machine with a GPU you can also run `python scripts/train.py`. To check the code on a laptop CPU in a
few minutes (the numbers will be meaningless), run `python scripts/train.py --smoke`.

## Test

```
python -m pytest tests -q
```

The tests cover data cleaning and test/train separation, the encoding layout, FedAvg weighting, that clients
send only trainable weights, gradient clipping and noise size, that epsilon shrinks with more noise and grows
with more rounds, and that plain, federated and DP training all run and learn a toy task.

## Run the demo app

```
python app/app.py
```

Then open http://127.0.0.1:7860. The **Ask** tab has Qwen write 4 answers and shows each reward model's
score and pick. The **Results** tab shows the accuracy table and plots from `results.json`. On a laptop CPU
one question takes about 1–2 minutes. Set `ARTIFACTS=...` to load another folder (for example the smoke-test
output, `artifacts_smoke`) and `PORT=...` if 7860 is taken.

## What the experiment does

| Step | Detail |
|---|---|
| Data | `HuggingFaceH4/ultrafeedback_binarized`. 5,000 train, 500 validation and 1,000 test pairs. Pairs are dropped if they are empty, identical, or the chosen answer scored less than 1 point higher. Test prompts never appear in training. |
| Clients | The 5,000 train pairs are split at random (IID) into 5 shards of 1,000. |
| Model | `distilbert-base-uncased` with a 1-number reward head. All 3 models start from the same initial weights and train the same layers (the last 2 transformer blocks + head, 14.8M of 67M parameters). |
| Loss | Bradley-Terry: `-log sigmoid(r_chosen - r_rejected)` |
| Centralized | All 5,000 pairs, 3 epochs |
| Federated | 3 rounds × 1 local epoch per client, then FedAvg weighted by client size. Only trainable weights leave a client. |
| Federated + DP | Same as federated, but each client trains with **DP-SGD**: Poisson-sampled batches, each pair's gradient clipped to norm 1.0, then Gaussian noise added. The privacy budget ε comes from Opacus's RDP accountant over all rounds (δ = 1e-4). Noise multipliers 0.6, 1.0 and 1.5 are tried (ε ≈ 7.9, 2.2 and 0.9), and the level is chosen on the **validation** set. |
| Metrics | Test accuracy (share of pairs where the chosen answer scores higher) with a 95% margin of error. Two reference points: the untrained model and a "pick the longer answer" rule. Communication cost per client per round. |

### Why the privacy is done this way

Clipping each client's whole update and adding noise at the server cannot work with only 5 clients: the
noise has to cover one entire client, and spread over 15M weights it buries the signal unless it is so small
that ε is meaningless. DP-SGD inside each client protects each individual preference record instead. It
gives a real (ε, δ) guarantee and leaves the model usable, and the server still only sees noised, clipped
updates.

### What changed from v1

| v1 | v2 |
|---|---|
| 500 synthetic pairs built from 7 template sentences | 6,500 real UltraFeedback pairs |
| Batch-level clipping and an invented ε formula | Per-pair DP-SGD and the Opacus RDP accountant |
| Privacy curve and centralized baseline typed in by hand | Both measured |
| 10 test pairs | 1,000 test pairs with error bars |
| No tests | 31 unit tests |
