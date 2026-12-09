"""Build docs/abstract.pdf and docs/report.pdf from an artifacts folder's results.json.

    python scripts/make_report.py                    # uses artifacts/ if present, else artifacts_smoke/
    python scripts/make_report.py artifacts          # explicit folder

Re-run after unzipping the Colab output into artifacts/ to get the real numbers.
"""
import json
import os
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
art = sys.argv[1] if len(sys.argv) > 1 else (
    "artifacts" if os.path.exists(os.path.join(ROOT, "artifacts", "results.json")) else "artifacts_smoke")
art_dir = os.path.join(ROOT, art)
R = json.load(open(os.path.join(art_dir, "results.json")))
SMOKE = bool(R.get("smoke_test"))
T, D, C = R["test"], R["data"], R["config"]
out_dir = os.path.join(ROOT, "docs")
os.makedirs(out_dir, exist_ok=True)

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

FD = os.environ.get("WINDIR", "C:/Windows") + "/Fonts/"
for n, f in [("Arial", "arial.ttf"), ("Arial-Bold", "arialbd.ttf"), ("Arial-Italic", "ariali.ttf"),
             ("Arial-BoldItalic", "arialbi.ttf")]:
    pdfmetrics.registerFont(TTFont(n, FD + f))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic",
                              boldItalic="Arial-BoldItalic")

ss = getSampleStyleSheet()
for _s in [x for x in ss.byName.values() if hasattr(x, "fontName")]:
    _s.fontName = "Arial-Bold" if "Bold" in _s.fontName else "Arial"
body = ParagraphStyle("body", parent=ss["Normal"], fontSize=10.5, leading=15, alignment=TA_JUSTIFY, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1f3a5f"))
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1f3a5f"))
title = ParagraphStyle("title", parent=ss["Title"], fontSize=21, leading=26, textColor=colors.HexColor("#1f3a5f"))
sub = ParagraphStyle("sub", parent=ss["Normal"], fontSize=11, alignment=1, textColor=colors.grey, spaceAfter=4)
bul = ParagraphStyle("bul", parent=body, leftIndent=14, bulletIndent=2, spaceAfter=3)
note = ParagraphStyle("note", parent=body, fontSize=9.5, leading=13, textColor=colors.HexColor("#8a1c1c"))
cell = ParagraphStyle("cell", parent=ss["Normal"], fontSize=9, leading=11.5)


def P(t, s=body):
    return Paragraph(t, s)


def B(items):
    return [Paragraph(i, bul, bulletText="•") for i in items]


def table(rows, widths, head=True):
    data = [[Paragraph(str(c), cell) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7f2")))
    t.setStyle(TableStyle(st))
    return t


def pct(m):
    return f"{m['accuracy'] * 100:.1f}% &plusmn; {m['ci95'] * 100:.1f}"


def footer(c, d):
    c.saveState()
    c.setFont("Arial", 8)
    c.setFillColor(colors.grey)
    c.drawCentredString(A4[0] / 2, 1.2 * cm, f"Federated RLHF v2  |  page {d.page}")
    c.restoreState()


TITLE = "Federated RLHF: Privacy-Preserving Reward Model Training with Federated Learning and Differential Privacy"
SMOKE_NOTE = ("<b>Important:</b> the numbers in this build come from a small CPU smoke test "
              f"({D['train']} training / {D['test']} test pairs). They only prove the pipeline runs end to end "
              "and are <b>not</b> meaningful accuracy results. The full experiment (5,000 train / 1,000 test pairs) "
              "is run on Colab and this document is regenerated from its <i>results.json</i>.")

# ---------------------------------------------------------------- abstract
abs_story = [
    P(TITLE, title), P("Problem Statement C7 &mdash; Abstract", sub), Spacer(1, 14),
    P("Abstract", h1),
    P("Aligning large language models with human feedback normally requires collecting users' preference "
      "judgements on a central server, which exposes sensitive data. This project investigates whether the "
      "reward models at the heart of RLHF can be trained <i>without</i> centralizing that feedback. "
      "We train three reward models on real human-preference data from the UltraFeedback dataset: "
      "(1) a <b>centralized</b> baseline, (2) a <b>federated</b> model in which five clients train locally and a "
      "server aggregates their weights with FedAvg, and (3) a <b>federated model with differential privacy</b>, "
      "in which each client applies DP-SGD (per-example gradient clipping and Gaussian noise) so that every "
      "update leaving a client is noised and carries a formal (&epsilon;, &delta;) guarantee."),
    P("Each reward model is a DistilBERT encoder with a scalar reward head, fine-tuned on its top two transformer "
      "blocks with the Bradley-Terry pairwise loss. Privacy loss is tracked with the Opacus RDP accountant, and "
      "the noise level is selected on a validation set. Models are compared by pairwise accuracy on held-out "
      "test pairs with 95% confidence intervals, against an untrained model and a longer-answer heuristic, "
      "and communication cost per client is reported. A Gradio demo lets Qwen2.5-0.5B-Instruct generate four "
      "answers to a question and shows which answer each reward model prefers."),
    P("The work provides a measured privacy-versus-accuracy trade-off and shows how federated training with "
      "per-record differential privacy keeps raw feedback on the user's device while still producing a usable "
      "reward model."),
    Spacer(1, 6),
    P("<b>Keywords:</b> RLHF, reward model, federated learning, FedAvg, differential privacy, DP-SGD, "
      "Bradley-Terry, UltraFeedback, DistilBERT."),
]
if SMOKE:
    abs_story += [Spacer(1, 8), P(SMOKE_NOTE, note)]
SimpleDocTemplate(os.path.join(out_dir, "abstract.pdf"), pagesize=A4, leftMargin=2.4 * cm, rightMargin=2.4 * cm,
                  topMargin=2.2 * cm, bottomMargin=2 * cm, title="Abstract - Federated RLHF v2").build(
    abs_story, onFirstPage=footer, onLaterPages=footer)

# ------------------------------------------------------------------ report
dp = T["federated_dp"]
S = [P(TITLE, title), P("Problem Statement C7 &mdash; Project Report", sub),
     P("Version 2 &nbsp;|&nbsp; Python package <i>fedrlhf</i>", sub), Spacer(1, 10)]
if SMOKE:
    S += [P(SMOKE_NOTE, note)]

S += [P("1. Introduction", h1),
      P("Reinforcement learning from human feedback (RLHF) aligns language models with human preferences. A reward "
        "model learns from pairs of answers where a human marked one as better, and is then used to steer the "
        "language model. The weak point is data: the preference pairs reflect personal judgements and are usually "
        "pooled on one server. This project asks how well a reward model can be trained when that feedback never "
        "leaves the user, and what extra protection differential privacy adds."),
      P("Scope: the models <i>rank</i> answers; they do not fine-tune the chatbot. DPO / policy optimisation is a "
        "deliberate scope cut and can be added as a separate module.")]

S += [P("2. Objectives", h1)] + B([
    "Train a centralized reward model on real preference data as the accuracy baseline.",
    "Train the same model with federated learning (FedAvg over 5 clients) so raw feedback stays local.",
    "Add DP-SGD inside each client for a formal (&epsilon;, &delta;) privacy guarantee, and measure the "
    "privacy-versus-accuracy trade-off.",
    "Evaluate fairly on held-out pairs with confidence intervals and reference baselines.",
    "Provide a demo app that shows the reward models' choices on freshly generated answers."])

S += [P("3. Methodology", h1), P("3.1 Data", h2),
      P("We use <i>HuggingFaceH4/ultrafeedback_binarized</i>. Pairs are dropped if either answer is empty, the two "
        "answers are identical, or the chosen answer scored less than 1 point higher than the rejected one. "
        f"After cleaning we use {D['train']} train, {D['val']} validation and {D['test']} test pairs "
        "(full run: 5,000 / 500 / 1,000). Test prompts never appear in training. The training pairs are split "
        f"at random (IID) into {C['n_clients']} equal client shards.")]

S += [P("3.2 Reward model and loss", h2),
      P("The model is <i>distilbert-base-uncased</i> with a one-number reward head. Prompt and answer are "
        "encoded together (the prompt is truncated so the answer is always kept). Only the last two transformer "
        "blocks and the head are trained (about 14.8M of 67M parameters); all three models start from identical "
        "initial weights. Training uses the Bradley-Terry loss "
        "<b>L = -log &sigma;(r<sub>chosen</sub> - r<sub>rejected</sub>)</b>, which pushes the chosen answer's score "
        "above the rejected one's.")]

S += [P("3.3 The three training regimes", h2),
      table([["Model", "Training", "Raw feedback leaves user?"],
             ["Centralized", "All pairs pooled; mini-batch training", "Yes (baseline)"],
             ["Federated", f"{C['n_clients']} clients train locally for 1 epoch per round; server averages trainable "
                           "weights, weighted by client size (FedAvg); repeated for several rounds", "No"],
             ["Federated + DP", "As federated, but each client uses DP-SGD: Poisson-sampled batches, per-pair "
                                "gradient clipping (norm 1.0) and Gaussian noise", "No; every update is also noised"]],
            [3.2 * cm, 9 * cm, 4.4 * cm]), Spacer(1, 6)]

S += [P("3.4 Differential privacy and why it is placed inside each client", h2),
      P("Clipping a client's whole update and adding noise at the server cannot work with only five clients: the "
        "noise must hide an entire client and, spread over millions of weights, either buries the signal or is "
        "so small that &epsilon; is meaningless. DP-SGD inside each client instead protects every individual "
        "preference record, gives a real (&epsilon;, &delta;) guarantee, and leaves a usable model. "
        "The privacy budget &epsilon; is computed by the Opacus RDP accountant over all rounds with "
        "&delta; = 1e-4. Several noise multipliers are tried and the one used is chosen on the "
        "<b>validation</b> set, never the test set.")]

S += [P("3.5 Metrics", h2)] + B([
    "<b>Test accuracy:</b> share of pairs where the chosen answer receives the higher reward, with a 95% "
    "margin of error.",
    "<b>Reference points:</b> the untrained model and a rule that picks the longer answer.",
    "<b>Communication cost:</b> number of parameters and megabytes sent per client per round."])

S += [P("4. System architecture", h1),
      table([["Module", "Role"],
             ["config.py", "All settings in one place"],
             ["data.py / encoding.py", "Load, clean, split and shard data; build model inputs (shared with the app)"],
             ["model.py", "Reward model, Bradley-Terry loss, scoring, loading saved models"],
             ["training.py", "Plain mini-batch training"],
             ["privacy.py", "DP-SGD (per-pair clipping + noise) and the epsilon accountant"],
             ["federated.py", "Client, Server, FedAvg and the round loop"],
             ["evaluation.py / plots.py", "Pairwise accuracy, baselines, training curves, privacy-vs-accuracy chart"],
             ["pipeline.py / scripts/train.py", "The full experiment, one method per step; command-line entry"],
             ["app/app.py", "Gradio demo: Qwen2.5-0.5B writes 4 answers, each reward model picks one"]],
            [5 * cm, 11.6 * cm]), Spacer(1, 4),
      P("The code has a unit-test suite (31 tests) covering data cleaning and train/test separation, encoding, "
        "FedAvg weighting, that clients send only trainable weights, clipping and noise size, that &epsilon; "
        "shrinks with more noise and grows with more rounds, and that plain, federated and DP training all run "
        "and learn a toy task.")]

S += [P("5. Experimental setup", h1),
      table([["Setting", "Value"],
             ["Dataset", C["dataset"]], ["Base model", C["base_model"]],
             ["Train / val / test pairs", f"{D['train']} / {D['val']} / {D['test']}"],
             ["Clients", C["n_clients"]], ["Max sequence length", C["max_len"]],
             ["Trainable layers", "top 2 transformer blocks + head"],
             ["Centralized epochs", C["central_epochs"]],
             ["Federated rounds x local epochs", f"{C['rounds']} x {C['local_epochs']}"],
             ["DP clip norm / delta", f"{C['dp_clip']} / {C['dp_delta']}"],
             ["DP noise multipliers tried", ", ".join(str(x) for x in C["dp_noise_levels"])],
             ["Random seed", C["seed"]], ["Device", R["device"]]],
            [6.5 * cm, 10.1 * cm])]

S += [P("6. Results", h1)]
if SMOKE:
    S += [P("Smoke-test run (CPU, tiny data) &mdash; shown only to demonstrate the output format.", note)]
S += [table([["Model", "Test accuracy (95% margin)", "Privacy"],
             ["Untrained model", pct(T["untrained"]), "-"],
             ["Longer-answer rule", pct(T["longer_answer"]), "-"],
             ["Centralized", pct(T["centralized"]), "none"],
             ["Federated (FedAvg)", pct(T["federated"]), "raw data stays local"],
             ["Federated + DP", pct(dp),
              f"&epsilon; = {dp['epsilon']}, &delta; = {dp['delta']}, noise = {dp['noise_multiplier']}"]],
            [4.6 * cm, 5.6 * cm, 6.4 * cm]), Spacer(1, 8)]

sweep_rows = [["Noise multiplier", "&epsilon;", "Validation acc.", "Test acc.", "Selected"]]
for s in R["dp_sweep"]:
    sweep_rows.append([s["noise_multiplier"], s["epsilon"], f"{s['val_accuracy'] * 100:.1f}%",
                       f"{s['test_accuracy'] * 100:.1f}%", "yes" if s["selected"] else ""])
S += [P("DP noise sweep (level chosen on validation data):", body), table(sweep_rows, [3.4 * cm] * 2 + [3.3 * cm] * 3),
      Spacer(1, 8),
      P(f"Communication: each client sends {R['communication']['params_sent_per_client_per_round']:,} parameters per "
        f"round (about {R['communication']['mb_per_client_per_round_fp32']} MB in fp32), because only the "
        "trainable layers are exchanged rather than the whole model.")]

for fn, cap in [("privacy_vs_accuracy.png", "Figure 1. Privacy (epsilon) versus test accuracy."),
                ("training_curves.png", "Figure 2. Training curves.")]:
    p = os.path.join(art_dir, fn)
    if os.path.exists(p):
        from reportlab.lib.utils import ImageReader
        w, h = ImageReader(p).getSize()
        W = 15 * cm
        S += [Spacer(1, 6), Image(p, width=W, height=W * h / w), P(cap, sub)]

S += [P("7. Discussion", h1)]
if SMOKE:
    S += [P("Because the smoke run uses only a few dozen pairs and one or two training steps, every model stays near "
            "chance (about 50-65%, within the wide margin of error) and no ranking between methods can be drawn. "
            "The expected pattern from the full run is: centralized highest; federated close to it, since IID "
            "shards and FedAvg lose little; and federated + DP lower, with accuracy falling as &epsilon; "
            "decreases. These expectations are to be confirmed against the full Colab results.")]
else:
    S += [P("Compare the rows of the results table: the gap between centralized and federated shows the cost of "
            "keeping data local; the gap between federated and federated + DP shows the cost of the formal privacy "
            "guarantee at the chosen &epsilon;. The sweep shows how accuracy changes as noise grows.")]
S += [P("Limitations: IID client shards (real users differ); a small encoder model rather than a large LLM; "
        "only the top layers are trained; and DP is applied per preference pair, assuming each pair belongs to one "
        "user.")]

S += [P("8. Conclusion and future work", h1),
      P("The project delivers a complete, tested pipeline that trains reward models three ways on real preference "
        "data, measures accuracy with confidence intervals, and quantifies privacy with a standard accountant. "
        "Federated training removes the need to centralize raw feedback, and DP-SGD adds a formal guarantee at a "
        "measured accuracy cost. Future work: non-IID clients, larger reward models, and a DPO module that uses "
        "the reward models to actually update the chatbot.")]

S += [P("9. How to run", h1)] + B([
    "Setup: <i>python -m venv .venv</i>, activate it, then <i>pip install -r requirements.txt</i>.",
    "Tests: <i>python -m pytest tests -q</i>.",
    "Train: run <i>notebooks/train_reward_models.ipynb</i> on Colab (T4 GPU, about 40 min) and unzip "
    "<i>artifacts.zip</i> into <i>artifacts/</i>; or <i>python scripts/train.py</i> on a GPU machine "
    "(<i>--smoke</i> for a quick CPU check).",
    "Demo: <i>python app/app.py</i>, then open http://127.0.0.1:7860.",
    "Regenerate these PDFs: <i>python scripts/make_report.py</i>."])

SimpleDocTemplate(os.path.join(out_dir, "report.pdf"), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                  topMargin=2 * cm, bottomMargin=2 * cm, title="Project Report - Federated RLHF v2").build(
    S, onFirstPage=footer, onLaterPages=footer)
print("built from", art, "->", out_dir)
