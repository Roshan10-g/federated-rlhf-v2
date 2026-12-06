"""Reward-model demo: Qwen writes 4 answers, 3 reward models each pick their favourite.

Run:  python app/app.py            (expects trained files in v2/artifacts/)
      ARTIFACTS=path/to/folder python app/app.py
"""
import html
import json
import os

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
gen_model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, torch_dtype="auto").to(DEVICE).eval()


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
                  f"<div class='body'>{html.escape(a)}</div></article>")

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
:root { --paper:#f6f4ef; --ink:#1d1d1b; --muted:#77736b; --line:#dcd8cf; --accent:#b5542c; }
.gradio-container { background: var(--paper) !important; max-width: 920px !important; margin: 0 auto !important;
  font-family: 'Inter', system-ui, sans-serif !important; color: var(--ink); }
.gradio-container * { box-shadow: none !important; }
#title h1 { font-family: 'Source Serif 4', Georgia, serif; font-weight: 600; font-size: 2rem; letter-spacing: -0.01em; margin: 8px 0 2px; }
#title p { color: var(--muted); margin: 0 0 8px; font-size: 0.95rem; }
.block, .form { background: transparent !important; border-color: var(--line) !important; }
textarea, input { background: #fff !important; border: 1px solid var(--line) !important; border-radius: 6px !important; }
button.primary { background: var(--ink) !important; color: var(--paper) !important; border: none !important; border-radius: 6px !important; }
button.primary:hover { background: #000 !important; }
.tab-nav button, [role=tab] { font-weight: 500 !important; }
[role=tab][aria-selected=true] { color: var(--ink) !important; border-color: var(--ink) !important; }
.verdict { font-size: 1.05rem; margin: 18px 0 10px; }
.note { color: var(--muted); font-size: 0.85rem; margin: 6px 0 0; }
.warn { color: var(--accent); font-size: 0.9rem; border-left: 2px solid var(--accent); padding-left: 10px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { padding: 9px 12px; border-bottom: 1px solid var(--line); text-align: left; }
thead th { font-weight: 500; color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }
.scores td { font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: 0.9rem; }
.scores td.pick { outline: 1.5px solid var(--accent); outline-offset: -4px; color: var(--accent); font-weight: 600; }
th.letter, .answer .letter { font-family: 'Source Serif 4', Georgia, serif; font-weight: 600; }
.answers { margin-top: 26px; display: grid; gap: 12px; }
.answer { background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; }
.answer.chosen { border-color: var(--accent); }
.answer header { display: flex; align-items: baseline; gap: 12px; margin-bottom: 6px; }
.answer .letter { font-size: 1.2rem; }
.tag { font-size: 0.78rem; color: var(--accent); }
.body { white-space: pre-wrap; line-height: 1.55; font-size: 0.93rem; }
.results td.num { font-family: 'JetBrains Mono', ui-monospace, monospace; }
.results .muted { color: var(--muted); }
.results tr.ref td { color: var(--muted); }
h3 { font-family: 'Source Serif 4', Georgia, serif; font-weight: 600; margin: 28px 0 6px; }
footer { display: none !important; }
"""

HEAD = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600'
        '&family=JetBrains+Mono:wght@400;600&family=Source+Serif+4:wght@600&display=swap">')

with gr.Blocks(title="Federated reward models") as demo:
    gr.HTML("<div id='title'><h1>Which answer is best?</h1>"
            "<p>Qwen writes four answers. Three reward models, trained centralized, federated, and federated "
            "with differential privacy, each pick their favourite.</p></div>")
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
