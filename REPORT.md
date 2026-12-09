# Federated RLHF v2: Privacy-Preserving Reward Models

## Abstract
Aligning language models with human feedback normally needs all users' preference data collected on one
server, which is a privacy risk. This project trains reward models (models that score how good an answer is)
on real human-preference data (UltraFeedback) **without centralizing it**. We compare three models:
Centralized (baseline), Federated (FedAvg across 5 clients), and Federated + Differential Privacy (DP-SGD).
We measure how much accuracy is lost when privacy is added. A demo app shows each model's pick among 4
answers written by Qwen2.5-0.5B.

## Problem
Human feedback is sensitive. Can we learn from it while keeping it on users' devices, and add a mathematical
privacy guarantee on top?

## Approach
| Model | Training | Privacy |
|---|---|---|
| Centralized | All data on one server | None |
| Federated | 5 clients train locally; server averages weights (FedAvg) | Data never leaves the client |
| Federated + DP | Same, plus DP-SGD (gradient clipping + noise) | Data stays local and updates are noised, with a measured (ε, δ) guarantee |

- **Data:** 5,000 train / 500 validation / 1,000 test preference pairs (chosen vs rejected answer).
- **Model:** DistilBERT with a 1-number reward head; only the last 2 blocks and head are trained.
- **Loss:** Bradley-Terry, which pushes the chosen answer's score above the rejected one's.
- **Privacy:** Opacus accountant; noise levels give ε ≈ 7.9, 2.2 and 0.9 (lower ε = stronger privacy).
- **Metric:** Test accuracy (how often the chosen answer scores higher), with a 95% margin of error,
  compared against an untrained model and a "pick the longer answer" rule.

## Key point
With only 5 clients, adding noise to whole client updates destroys the model. DP-SGD inside each client
protects individual preference records and still keeps the model usable.

## What it delivers
- Reward-model training code (the `fedrlhf` package) and 31 unit tests.
- Results: accuracy table, training curves, and a privacy-vs-accuracy chart.
- Gradio demo app (Ask tab and Results tab).

## How to run
```
cd federated-rlhf-v2
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q                      # tests, seconds
$env:ARTIFACTS="artifacts_smoke"; python app/app.py   # demo, open http://127.0.0.1:7860
```
Full training: upload `notebooks/train_reward_models.ipynb` to Google Colab (T4 GPU), run all (~40 min),
unzip `artifacts.zip` into `artifacts/`, then run `python app/app.py`.

## Note
`artifacts_smoke/` comes from a tiny CPU test (40 pairs), so its accuracy numbers only prove the pipeline
works. Real results need the Colab run.

## Scope
No DPO. The models rank answers and do not change the chatbot. It can be added later as its own module.
