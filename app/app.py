"""Reward-model demo: Qwen writes 4 answers, 3 reward models each pick their favourite.

Run:  python app/app.py            (expects trained files in v2/artifacts/)
      ARTIFACTS=path/to/folder python app/app.py
"""
import html
import json
import os
import re

import gradio as gr
import torch
from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForSequenceClassification,
                          AutoTokenizer)

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.environ.get("ARTIFACTS", os.path.join(HERE, "..", "artifacts"))
GEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
N_ANSWERS = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RM_NAMES = {"centralized": "Centralized", "federated": "Federated", "federated_dp": "Federated + DP"}

with open(os.path.join(ART, "results.json"), encoding="utf-8") as f:
    RESULTS = json.load(f)
CFG = RESULTS["config"]

# ---- reward models -------------------------------------------------------
rm_tok = AutoTokenizer.from_pretrained(os.path.join(ART, "base"))
rm_cfg = AutoConfig.from_pretrained(os.path.join(ART, "base"))
REWARD_MODELS = {}
for key in RM_NAMES:
    m = AutoModelForSequenceClassification.from_config(rm_cfg)
    state = torch.load(os.path.join(ART, f"{key}.pt"), map_location="cpu")
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    REWARD_MODELS[key] = m.to(DEVICE).eval()

# ---- answer generator ----------------------------------------------------
gen_tok = AutoTokenizer.from_pretrained(GEN_MODEL)
gen_model = AutoModelForCausalLM.from_pretrained(   # bf16 is very slow on most CPUs, so use fp32 there
    GEN_MODEL, dtype=torch.float16 if DEVICE == "cuda" else torch.float32).to(DEVICE).eval()


def encode(prompt, answer):
    """Same encoding as training: [CLS] prompt(cut) [SEP] answer(cut) [SEP]."""
    p = rm_tok(prompt, add_special_tokens=False)["input_ids"][:CFG["max_prompt_tokens"]]
    a = rm_tok(answer, add_special_tokens=False)["input_ids"][:CFG["max_len"] - len(p) - 3]
    return [rm_tok.cls_token_id] + p + [rm_tok.sep_token_id] + a + [rm_tok.sep_token_id]


@torch.no_grad()
def score(model, prompt, answers):
    seqs = [encode(prompt, a) for a in answers]
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), rm_tok.pad_token_id)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE)).logits.squeeze(-1).tolist()


@torch.no_grad()
def generate(question, max_new_tokens):
    text = gen_tok.apply_chat_template([{"role": "user", "content": question}],
                                       tokenize=False, add_generation_prompt=True)
    inputs = gen_tok(text, return_tensors="pt").to(DEVICE)
    out = gen_model.generate(**inputs, do_sample=True, temperature=0.9, top_p=0.95,
                             max_new_tokens=int(max_new_tokens), num_return_sequences=N_ANSWERS,
                             pad_token_id=gen_tok.eos_token_id)
    n = inputs["input_ids"].shape[1]
    return [gen_tok.decode(o[n:], skip_special_tokens=True).strip() for o in out]


# ---- rendering -----------------------------------------------------------
LETTERS = "ABCD"


def light_markdown(text):
    """Escape, then render only **bold** and collapse blank-line runs."""
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return re.sub(r"\n{3,}", "\n\n", t)


def render(question, answers, scores):
    picks = {k: max(range(len(answers)), key=lambda i: s[i]) for k, s in scores.items()}

    head = "".join(f"<th>{RM_NAMES[k]}</th>" for k in RM_NAMES)
    rows = ""
    for i in range(len(answers)):
        cells = ""
        for k in RM_NAMES:
            cls = ' class="pick"' if picks[k] == i else ""
            cells += f"<td{cls}>{scores[k][i]:+.2f}</td>"
        rows += f"<tr><th class='letter'>{LETTERS[i]}</th>{cells}</tr>"

    agree = len(set(picks.values())) == 1
    verdict = (f"All three models pick answer <b>{LETTERS[picks['centralized']]}</b>." if agree else
               "The models disagree: " + ", ".join(f"{RM_NAMES[k]} picks <b>{LETTERS[v]}</b>" for k, v in picks.items()) + ".")

    cards = ""
    for i, a in enumerate(answers):
        who = [RM_NAMES[k] for k, v in picks.items() if v == i]
        tag = f"<span class='tag'>picked by {', '.join(who)}</span>" if who else ""
        cards += (f"<article class='answer{' chosen' if who else ''}'>"
                  f"<header><span class='letter'>{LETTERS[i]}</span>{tag}</header>"
                  f"<div class='body'>{light_markdown(a)}</div></article>")

    return (f"<section class='scores'><p class='verdict'>{verdict}</p>"
            f"<table><thead><tr><th></th>{head}</tr></thead><tbody>{rows}</tbody></table>"
            f"<p class='note'>Reward scores. Higher means the model thinks the answer is better; "
            f"the outlined cell is each model's pick.</p></section>"
            f"<section class='answers'>{cards}</section>")


def run(question, max_new_tokens):
    question = (question or "").strip()
    if not question:
        return "<p class='note'>Type a question first.</p>"
    answers = generate(question, max_new_tokens)
    scores = {k: score(m, question, answers) for k, m in REWARD_MODELS.items()}
    return render(question, answers, scores)


REF = ' class="ref"'


def results_table():
    t = RESULTS["test"]
    rows = [("Untrained model", t["untrained"], "—"),
            ("Pick the longer answer", t["longer_answer"], "—"),
            ("Centralized", t["centralized"], "none: all data pooled"),
            ("Federated", t["federated"], "data stays on clients"),
            ("Federated + DP", t["federated_dp"],
             f"ε = {t['federated_dp']['epsilon']:.2f}, δ = {t['federated_dp']['delta']:g}")]
    body = "".join(
        f"<tr{REF if i < 2 else ''}><td>{n}</td><td class='num'>{r['accuracy'] * 100:.1f}%</td>"
        f"<td class='num muted'>± {r['ci95'] * 100:.1f}</td><td>{p}</td></tr>"
        for i, (n, r, p) in enumerate(rows))
    sweep = "".join(
        f"<tr><td class='num'>{d['noise_multiplier']}</td><td class='num'>{d['epsilon']:.2f}</td>"
        f"<td class='num'>{d['val_accuracy'] * 100:.1f}%</td><td class='num'>{d['test_accuracy'] * 100:.1f}%</td>"
        f"<td>{'selected' if d['selected'] else ''}</td></tr>" for d in RESULTS["dp_sweep"])
    d = RESULTS["data"]
    warn = ("<p class='warn'>These numbers come from a smoke test on a tiny slice of data and mean nothing. "
            "Load the Colab artifacts for real results.</p>" if RESULTS.get("smoke_test") else "")
    return (f"{warn}<p class='note'>Accuracy on {d['test']} held-out UltraFeedback pairs: the share of pairs where the "
            f"preferred answer gets the higher score. 50% is a coin flip.</p>"
            f"<table class='results'><thead><tr><th>Model</th><th>Accuracy</th><th>95% margin</th><th>Privacy</th></tr></thead>"
            f"<tbody>{body}</tbody></table>"
            f"<h3>Privacy sweep</h3><table class='results'><thead><tr><th>Noise σ</th><th>ε</th><th>Validation</th>"
            f"<th>Test</th><th></th></tr></thead><tbody>{sweep}</tbody></table>")


CSS = """
/* Crisp, readable text: native system fonts (ClearType on Windows), 16px base, dark text, no faded greys. */
:root { --paper:#faf8f4; --card:#ffffff; --ink:#1a1a18; --soft:#45433e; --muted:#5f5b53; --line:#d9d4c9;
  --accent:#a8461f; --accent-bg:#fbefe8;
  --sans: "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
  --serif: Georgia, "Times New Roman", serif;
  --mono: Consolas, "Cascadia Mono", ui-monospace, Menlo, monospace; }
html, body, gradio-app, .main, .wrap.app { background: var(--paper) !important; }
body, .gradio-container, .gradio-container * { text-rendering: optimizeLegibility;
  filter: none !important; backdrop-filter: none !important; text-shadow: none !important; box-shadow: none !important; }
.gradio-container { max-width: 880px !important; margin: 0 auto !important; padding: 28px 20px 60px !important;
  font-family: var(--sans) !important; font-size: 16px !important; line-height: 1.6; color: var(--ink) !important;
  --color-accent: var(--ink); --slider-color: var(--ink); --loader-color: var(--accent); --color-accent-soft: #eee9df;
  --body-text-color: var(--ink); --body-text-color-subdued: var(--muted); --block-label-text-color: var(--soft);
  --input-placeholder-color: #8a857b; --block-label-text-size: 15px; --block-label-text-weight: 600;
  --font: var(--sans); --font-mono: var(--mono); }
/* Gradio fades the output while it works; keep the previous answer readable */
.pending, .generating { opacity: 1 !important; }

#title h1 { font-family: var(--serif); font-weight: 700; font-size: 2.1rem; line-height: 1.2; margin: 0 0 8px; color: var(--ink); }
#title p { color: var(--soft); margin: 0 0 6px; font-size: 1.02rem; max-width: 660px; }
#title .how { color: var(--muted); font-size: 0.95rem; margin-top: 10px; }
#title .how b { color: var(--ink); font-weight: 600; }

.block, .form { background: transparent !important; border-color: transparent !important; }
textarea, input[type=text], input[type=number] { background: var(--card) !important; color: var(--ink) !important;
  font-family: var(--sans) !important; font-size: 16px !important; border: 1px solid var(--line) !important;
  border-radius: 8px !important; }
textarea { padding: 12px 14px !important; }
textarea:focus, input:focus { border-color: var(--ink) !important; }
input[type=range] { accent-color: var(--ink); }
button.primary { background: var(--ink) !important; color: #fff !important; border: none !important; border-radius: 8px !important;
  font-family: var(--sans) !important; font-size: 16px !important; font-weight: 600 !important; min-height: 48px; }
button.primary:hover { background: #000 !important; }
[role=tab] { font-family: var(--sans) !important; font-size: 15px !important; font-weight: 500 !important; color: var(--muted) !important; }
[role=tab][aria-selected=true] { color: var(--ink) !important; font-weight: 600 !important; border-color: var(--ink) !important; }

.verdict { font-size: 1.12rem; margin: 26px 0 12px; color: var(--ink); }
.verdict b { color: var(--accent); }
.note { color: var(--muted); font-size: 0.93rem; margin: 8px 0 0; }
.warn { color: var(--accent); background: var(--accent-bg); font-size: 0.95rem; border-left: 3px solid var(--accent);
  padding: 10px 14px; border-radius: 0 6px 6px 0; }

table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; border: none !important; background: var(--card); }
th, td { padding: 11px 14px; border: none !important; border-bottom: 1px solid var(--line) !important;
  text-align: left; background: transparent !important; color: var(--ink); font-size: 15px; }
thead th { font-weight: 600; color: var(--soft); font-size: 14px; border-bottom: 2px solid var(--ink) !important; }
.scores td { font-family: var(--mono); font-size: 15px; }
.scores td.pick { background: var(--accent-bg) !important; color: var(--accent); font-weight: 700; }
th.letter, .answer .letter { font-family: var(--serif); font-weight: 700; color: var(--ink); }

.answers { margin-top: 28px; display: grid; gap: 14px; }
.answer { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 16px 20px; }
.answer.chosen { border: 1.5px solid var(--accent); }
.answer header { display: flex; align-items: baseline; gap: 12px; margin-bottom: 8px; }
.answer .letter { font-size: 1.35rem; }
.tag { font-size: 14px; font-weight: 600; color: var(--accent); background: var(--accent-bg); padding: 2px 10px; border-radius: 999px; }
.body { white-space: pre-wrap; line-height: 1.65; font-size: 16px; color: var(--ink); }

.results td.num { font-family: var(--mono); }
.results .muted { color: var(--muted); }
.results tr.ref td { color: var(--muted); font-style: italic; }
h3 { font-family: var(--serif); font-weight: 700; font-size: 1.3rem; margin: 32px 0 8px; color: var(--ink); }
[data-testid=block-info], .block-info, label > span:first-child { font-size: 15px !important; font-weight: 600 !important; color: var(--soft) !important; }
footer { display: none !important; }
"""

HEAD = ""

with gr.Blocks(title="Federated reward models") as demo:
    gr.HTML("<div id='title'><h1>Which answer is best?</h1>"
            "<p>Ask anything. A small chatbot writes four different answers, and three judges pick the one "
            "they like most.</p>"
            "<p class='how'>The judges learned from the same kind of human feedback in three ways: "
            "<b>Centralized</b> saw all the data in one place, <b>Federated</b> learned without the data "
            "leaving each user, and <b>Federated + DP</b> also added privacy noise. "
            "Do they still agree?</p></div>")
    with gr.Tab("Ask"):
        q = gr.Textbox(label="Question", placeholder="e.g. How do I keep basil alive indoors?", lines=2)
        with gr.Row():
            length = gr.Slider(64, 384, value=192, step=32, label="Answer length (tokens)")
            go = gr.Button("Generate and score", variant="primary")
        out = gr.HTML()
        go.click(run, [q, length], out)
        q.submit(run, [q, length], out)
    with gr.Tab("Results"):
        gr.HTML(results_table())
        with gr.Row():
            for img, cap in [("training_curves.png", "Validation accuracy during training"),
                             ("privacy_vs_accuracy.png", "Privacy vs accuracy")]:
                p = os.path.join(ART, img)
                if os.path.exists(p):
                    gr.Image(p, label=cap, show_label=True, interactive=False)

if __name__ == "__main__":
    demo.launch(css=CSS, head=HEAD, theme=gr.themes.Base(), server_port=int(os.environ.get("PORT", 7860)))
