"""The whole experiment, one method per step. The notebook calls the steps one by one;
`scripts/train.py` calls `run_all()`.

Outputs in cfg['out_dir']: centralized.pt, federated.pt, federated_dp.pt (fp16 state dicts),
base/ (tokenizer + model config), results.json, training_curves.png, privacy_vs_accuracy.png,
plus <out_dir>.zip with all of it.
"""
import json
import os
import shutil
import time

import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

from . import plots
from .data import prepare_data
from .encoding import tokenize_pairs
from .evaluation import evaluate, length_baseline
from .federated import run_federated
from .model import build_model, count_params
from .privacy import epsilon_for
from .training import train_plain
from .utils import device_name, set_seed

hf_logging.set_verbosity_error()
MODEL_NAMES = ["centralized", "federated", "federated_dp"]


def _copy(state):
    return {k: v.detach().cpu().clone() for k, v in state.items()}


class Experiment:
    def __init__(self, cfg, log=print):
        self.cfg, self.log = cfg, log
        self.out = cfg["out_dir"]
        os.makedirs(self.out, exist_ok=True)
        self.timings, self.curves, self.results = {}, {}, {}
        self.states = {}

    def _timed(self, key, t0):
        self.timings[key] = round(time.time() - t0, 1)

    # Step 1
    def prepare_data(self):
        t0 = time.time()
        self.shards, self.val_pairs, self.test_pairs, self.data_info = prepare_data(self.cfg)
        self._timed("data", t0)
        self.log(json.dumps(self.data_info, indent=1))
        return self.data_info

    # Step 2
    def tokenize(self):
        cfg = self.cfg
        self.tok = AutoTokenizer.from_pretrained(cfg["base_model"])
        self.T_clients = [tokenize_pairs(self.tok, s, cfg) for s in self.shards]
        self.T_train = [x for s in self.T_clients for x in s]
        self.T_val = tokenize_pairs(self.tok, self.val_pairs, cfg)
        self.T_test = tokenize_pairs(self.tok, self.test_pairs, cfg)
        lens = [len(x["c"]) for x in self.T_train] + [len(x["r"]) for x in self.T_train]
        capped = sum(l >= cfg["max_len"] for l in lens) / len(lens)
        self.log(f"tokens per input: median {sorted(lens)[len(lens) // 2]}, max {max(lens)}, "
                 f"{capped * 100:.1f}% hit the {cfg['max_len']} cap")

    # Step 3
    def build_model(self):
        """One model object, reused for every run; all runs start from INIT weights."""
        set_seed(self.cfg["seed"])
        self.model = build_model(self.cfg, self.tok.pad_token_id)
        self.init_state = _copy(self.model.state_dict())
        self.n_trainable, n_all = count_params(self.model)
        self.log(f"trainable params: {self.n_trainable / 1e6:.1f}M of {n_all / 1e6:.1f}M")
        self.results["untrained"] = evaluate(self.model, self.T_test)
        self.results["longer_answer"] = length_baseline(self.test_pairs)
        self.log(f"untrained model test accuracy: {self.results['untrained']}")
        self.log(f"'pick the longer answer' baseline: {self.results['longer_answer']}")

    def _load(self, state):
        self.model.load_state_dict(state)
        return self.model

    # Step 4
    def train_centralized(self):
        t0, cfg = time.time(), self.cfg
        model = self._load(self.init_state)
        self.curves["centralized"] = []
        for ep in range(cfg["central_epochs"]):
            loss = train_plain(model, self.T_train, cfg, 1, seed=cfg["seed"] + ep, desc="centralized")
            v = evaluate(model, self.T_val)
            self.curves["centralized"].append({"step": ep + 1, "train_loss": round(loss, 4), "val_accuracy": v["accuracy"]})
            self.log(f"[centralized] epoch {ep + 1}: train loss {loss:.4f} | val acc {v['accuracy'] * 100:.1f}%")
        self.states["centralized"] = _copy(model.state_dict())
        self._timed("centralized", t0)

    # Step 5
    def train_federated(self):
        t0 = time.time()
        state, self.curves["federated"], self.federated_clients = run_federated(
            self.model, self.init_state, self.T_clients, self.T_val, self.cfg, tag="federated", log=self.log)
        self.states["federated"] = state
        self._timed("federated", t0)

    # Step 6
    def train_federated_dp(self):
        t0, cfg = time.time(), self.cfg
        self.dp_sweep, self.dp_states, self.curves["dp"] = [], {}, {}
        for sigma in cfg["dp_noise_levels"]:
            eps = max(epsilon_for(sigma, len(s), cfg) for s in self.T_clients)
            self.log(f"\n=== DP noise multiplier {sigma} -> epsilon {eps:.2f} (delta {cfg['dp_delta']}) ===")
            state, curve, clients = run_federated(self.model, self.init_state, self.T_clients, self.T_val, cfg,
                                                  sigma=sigma, tag=f"fed+dp s={sigma}", log=self.log)
            self.dp_states[sigma] = state
            self.curves["dp"][str(sigma)] = curve
            self.dp_sweep.append({"noise_multiplier": sigma, "epsilon": round(eps, 3), "delta": cfg["dp_delta"],
                                  "val_accuracy": curve[-1]["val_accuracy"],
                                  "skipped_pairs": sum(c.get("skipped_pairs", 0) for c in clients)})
        # choose on validation, never on test
        eligible = [d for d in self.dp_sweep if d["epsilon"] <= cfg["dp_max_epsilon"]] or self.dp_sweep
        best = max(eligible, key=lambda d: d["val_accuracy"])
        for d in self.dp_sweep:
            d["selected"] = d is best
            self.log(f"  sigma {d['noise_multiplier']:<4} eps {d['epsilon']:>6.2f}  val acc {d['val_accuracy'] * 100:5.1f}%"
                     + ("   <- selected" if d["selected"] else ""))
        self.dp_best = best
        self.states["federated_dp"] = self.dp_states[best["noise_multiplier"]]
        self._timed("federated_dp_sweep", t0)

    # Step 7
    def evaluate_test(self):
        t0 = time.time()
        for name in ["centralized", "federated"]:
            self.results[name] = evaluate(self._load({**self.init_state, **self.states[name]}), self.T_test)
        for d in self.dp_sweep:
            d["test_accuracy"] = evaluate(self._load({**self.init_state, **self.dp_states[d["noise_multiplier"]]}),
                                          self.T_test)["accuracy"]
        self.results["federated_dp"] = {
            **evaluate(self._load({**self.init_state, **self.states["federated_dp"]}), self.T_test),
            "noise_multiplier": self.dp_best["noise_multiplier"], "epsilon": self.dp_best["epsilon"],
            "delta": self.cfg["dp_delta"]}
        self._timed("test_eval", t0)
        self.log(self.results_table())
        return self.results

    def results_table(self):
        lines = [f"\n{'model':<16}{'test accuracy':>16}{'± 95%':>9}   privacy"]
        for name in ["untrained", "longer_answer"] + MODEL_NAMES:
            r = self.results[name]
            priv = (f"eps={r['epsilon']:.2f}" if "epsilon" in r else "none (data pooled)" if name == "centralized"
                    else "data stays on clients" if name == "federated" else "-")
            lines.append(f"{name:<16}{r['accuracy'] * 100:>15.1f}%{r['ci95'] * 100:>8.1f}   {priv}")
        return "\n".join(lines)

    # Step 8
    def plot(self, show=False):
        figs = [plots.training_curves(self.curves, os.path.join(self.out, "training_curves.png")),
                plots.privacy_vs_accuracy(self.dp_sweep, self.results, os.path.join(self.out, "privacy_vs_accuracy.png"))]
        if show:
            plt.show()
        else:
            for f in figs:
                plt.close(f)

    # Step 9
    def save(self):
        for name in MODEL_NAMES:
            full = {**self.init_state, **self.states[name]}
            torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in full.items()},
                       os.path.join(self.out, f"{name}.pt"))
        self.tok.save_pretrained(os.path.join(self.out, "base"))
        self.model.config.save_pretrained(os.path.join(self.out, "base"))
        report = {
            "version": "v2", "created": time.strftime("%Y-%m-%d %H:%M:%S"), "device": device_name(),
            "smoke_test": self.cfg["smoke_test"], "config": self.cfg, "data": self.data_info,
            "test": self.results, "dp_sweep": self.dp_sweep, "curves": self.curves,
            "federated_clients": self.federated_clients,
            "communication": {"params_sent_per_client_per_round": self.n_trainable,
                              "mb_per_client_per_round_fp32": round(self.n_trainable * 4 / 1e6, 1)},
            "timings_sec": self.timings,
        }
        with open(os.path.join(self.out, "results.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        zip_path = shutil.make_archive(self.out, "zip", self.out)
        self.log(f"saved: {sorted(os.listdir(self.out))}")
        self.log(f"zip: {zip_path} ({os.path.getsize(zip_path) / 1e6:.0f} MB)")
        return zip_path

    def run_all(self):
        self.prepare_data()
        self.tokenize()
        self.build_model()
        self.train_centralized()
        self.train_federated()
        self.train_federated_dp()
        self.evaluate_test()
        self.plot()
        return self.save()
