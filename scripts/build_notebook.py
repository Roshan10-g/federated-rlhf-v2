"""Generate notebooks/train_reward_models.ipynb from the fedrlhf package.

The notebook is self-contained (the repo is private, so Colab can't git clone it): its first cells
write the package files with %%writefile, then one cell per experiment step calls the package.
Run this after changing anything in fedrlhf/:   python scripts/build_notebook.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "fedrlhf")
DST = os.path.join(ROOT, "notebooks", "train_reward_models.ipynb")
MODULES = ["__init__", "config", "utils", "data", "encoding", "model", "training",
           "privacy", "federated", "evaluation", "plots", "pipeline"]


def src(text):
    parts = text.rstrip("\n").split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": src(text.strip("\n"))}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src(text.strip("\n"))}


INTRO = """
# Federated RLHF v2: training 3 reward models

This notebook trains three DistilBERT reward models on UltraFeedback preference pairs and measures
how well each one picks the better answer:

| Model | How it is trained | Raw feedback leaves the user? |
|---|---|---|
| `centralized` | all pairs pooled on one server | yes (baseline) |
| `federated` | 5 clients train locally, the server averages them (FedAvg) | no |
| `federated_dp` | same, plus differential privacy inside each client (DP-SGD) | no, and each update is noised |

**Runtime:** Colab with a T4 GPU (Runtime → Change runtime type → T4 GPU), then Runtime → Run all.
About 40 minutes.

**Output:** `artifacts.zip` with `centralized.pt`, `federated.pt`, `federated_dp.pt`, the tokenizer,
`results.json` and two plots. Unzip it into `artifacts/` in the repo; the demo app loads it from there.
"""

STEPS = [
    ("""
## Step 1. Prepare the data
UltraFeedback rows hold a prompt, a `chosen` answer and a `rejected` answer, each scored by GPT-4.
Cleaning drops empty or identical answers, pairs whose scores differ by less than 1 point, and duplicate
prompts. Test pairs come from the official `test_prefs` split; train and validation come from
`train_prefs`, minus any prompt seen in test. The 5,000 train pairs are split at random into 5 clients.
(`fedrlhf/data.py`)
""", """
info = exp.prepare_data()
ex = exp.shards[0][0]
print("\\nExample pair\\nPROMPT:", ex["prompt"][:200], "\\nCHOSEN:", ex["chosen"][:200], "\\nREJECTED:", ex["rejected"][:200])
"""),
    ("""
## Step 2. Tokenize
Each input is `[CLS] prompt [SEP] answer [SEP]`: the prompt is cut to 128 tokens and the answer fills
the rest of 384. The demo app uses the same function. (`fedrlhf/encoding.py`)
""", "exp.tokenize()"),
    ("""
## Step 3. Build the model and measure the starting point
DistilBERT with a 1-number reward head. All three models start from these same weights and train the
same layers (the last 2 transformer blocks + head). Two reference points: the untrained model, and a rule
that always picks the longer answer. (`fedrlhf/model.py`, `fedrlhf/evaluation.py`)
""", "exp.build_model()"),
    ("""
## Step 4. Train the centralized model (baseline)
All 5,000 pairs in one place, 3 epochs, Bradley-Terry loss. This is the "no privacy" upper bound.
(`fedrlhf/training.py`)
""", "exp.train_centralized()"),
    ("""
## Step 5. Train the federated model
3 rounds. Each round, every client starts from the global model, trains 1 epoch on its own 1,000 pairs and
sends back only its trainable weights; the server averages them, weighted by client size (FedAvg).
(`fedrlhf/federated.py`)
""", "exp.train_federated()"),
    ("""
## Step 6. Train the federated + privacy model
Same as Step 5, but each client trains with DP-SGD: each pair's gradient is clipped to norm 1.0 and
Gaussian noise is added before every update (`fedrlhf/privacy.py`). Three noise levels are tried; the
Opacus accountant gives each one's privacy budget epsilon. The level is chosen on the **validation** set,
never the test set.
""", "exp.train_federated_dp()"),
    ("""
## Step 7. Evaluate on the 1,000 test pairs
Accuracy = share of test pairs where the preferred answer scores higher (50% = coin flip).
`± 95%` is the margin of error: with 1,000 pairs, differences under about 3 points are not meaningful.
""", "results = exp.evaluate_test()"),
    ("""
## Step 8. Plots
1. Validation accuracy during training, for every model.
2. Privacy vs accuracy: the measured test accuracy at each noise level.
""", "exp.plot(show=True)"),
    ("""
## Step 9. Save and download
""", """
zip_path = exp.save()
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)
"""),
]


def main():
    cells = [md(INTRO), code("""
# Setup
import sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets", "opacus"], check=True)
import os
os.makedirs("fedrlhf", exist_ok=True)
""")]
    cells.append(md("""
## The project code
The next cells write the `fedrlhf` package, the same files as in the GitHub repo. Read them here or in the
repo; the experiment cells below only call into it.
"""))
    for mod in MODULES:
        with open(os.path.join(PKG, f"{mod}.py"), encoding="utf-8") as f:
            cells.append(code(f"%%writefile fedrlhf/{mod}.py\n" + f.read()))
    cells.append(md("""
## Config
Every setting is in `fedrlhf/config.py`. Set `SMOKE = True` for a few-minute run on tiny data that only
checks the code works.
"""))
    cells.append(code("""
import json
from fedrlhf.config import make_config
from fedrlhf.pipeline import Experiment
from fedrlhf.utils import device_name

SMOKE = False
cfg = make_config(smoke=SMOKE)
print("device:", device_name())
print(json.dumps(cfg, indent=1))
exp = Experiment(cfg)
"""))
    for text, body in STEPS:
        cells += [md(text), code(body)]

    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}}}
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    with open(DST, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"wrote {os.path.relpath(DST, ROOT)} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
