# Federated RLHF v2: federated, privacy-preserving reward models

v2 replaces the v1 pipeline in the repo root. v1 is still there for reference. v2 trains three real
reward models on real UltraFeedback data and measures them honestly. A demo UI comes after the
results are in.

## The plan

1. Train 3 DistilBERT reward models: **centralized**, **federated**, **federated + privacy**.
2. Qwen2.5-0.5B-Instruct writes 4 candidate answers to a question.
3. Each reward model scores the 4 answers and picks its favourite.
4. The UI shows each model's pick, with the accuracy table beside it.

v2 does not run DPO. The models rank answers; they don't change the chatbot. That's a deliberate
scope cut. DPO can be added later.

## Folder

```
v2/
  training/
    train_reward_models.py     source of truth (cells marked "# %%")
    train_reward_models.ipynb  Colab notebook, generated:  python build_notebook.py
    build_notebook.py
  app/app.py                   the demo UI (Gradio)
  artifacts/                   unzip the Colab output here
```

## Run the training (Colab)

1. Open `training/train_reward_models.ipynb` in Google Colab (File → Upload notebook).
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → Run all. It takes about 40 minutes, and `artifacts.zip` downloads at the end.
4. Unzip it into `v2/artifacts/`.

The zip contains `centralized.pt`, `federated.pt`, `federated_dp.pt` (fp16), `base/` (tokenizer + config),
`results.json`, `training_curves.png` and `privacy_vs_accuracy.png`.

To check the code on a laptop CPU in a few minutes (the numbers will be meaningless), run
`SMOKE=1 python train_reward_models.py`.

## Run the UI

```
pip install gradio torch transformers
python app/app.py
```

Then open http://127.0.0.1:7860. The **Ask** tab has Qwen write 4 answers and shows each reward
model's score and pick. The **Results** tab shows the accuracy table and plots from `results.json`.
On a laptop CPU, one question takes about 1–2 minutes. Set `PORT=...` if 7860 is taken, and
`ARTIFACTS=...` to point at another folder.

## What the training does

| Step | Detail |
|---|---|
| Data | `HuggingFaceH4/ultrafeedback_binarized`. 5,000 train, 500 validation and 1,000 test pairs. Pairs are dropped if they are empty, identical, or the chosen answer scored less than 1 point higher. Test prompts never appear in training. |
| Clients | The 5,000 train pairs are split at random (IID) into 5 shards of 1,000. |
| Model | `distilbert-base-uncased` with a 1-number reward head. All 3 models start from the same initial weights and train the same layers (the last 2 transformer blocks + head, 14.8M of 67M parameters). |
| Loss | Bradley-Terry: `-log sigmoid(r_chosen - r_rejected)` |
| Centralized | All 5,000 pairs, 3 epochs |
| Federated | 3 rounds × 1 local epoch per client, then FedAvg weighted by client size. Only weights leave a client. |
| Federated + DP | Same as federated, but each client trains with **DP-SGD**: Poisson-sampled batches, each pair's gradient is clipped to norm 1.0, then Gaussian noise is added. The privacy budget ε is computed with Opacus's RDP accountant over all rounds (δ = 1e-4). Noise multipliers 0.6, 1.0 and 1.5 are tried (ε ≈ 7.9, 2.2 and 0.9), and the level is chosen on the **validation** set. |
| Metrics | Test accuracy (share of pairs where the chosen answer scores higher) with a 95% margin of error. Two reference points: the untrained model and a "pick the longer answer" rule. |

### Why the privacy is done this way

The plan's first idea was to clip each client's whole update and add noise at the server. With only
5 clients that cannot work. The noise has to cover one entire client, and spread over 15M weights
it buries the signal unless the noise is so small that ε is meaningless. DP-SGD inside each client
protects each individual preference record instead. It gives a real (ε, δ) guarantee and leaves the
model usable. The server still only ever sees noised, clipped updates.

### What changed from v1

| v1 | v2 |
|---|---|
| 500 synthetic pairs built from 7 template sentences | 6,500 real UltraFeedback pairs |
| Batch-level clipping and an invented ε formula | Per-pair DP-SGD and the Opacus RDP accountant |
| Privacy curve and centralized baseline typed in by hand | Both measured |
| 10 test pairs | 1,000 test pairs with error bars |
