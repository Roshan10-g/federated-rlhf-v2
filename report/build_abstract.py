"""Build report/Abstract_Final.docx (the project abstract). Export to PDF with Word afterwards.

Focus: the problem statement and the approach. No accuracy numbers.
Run:  python report/build_abstract.py
"""
import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Abstract_Final.docx")

TITLE = "Federated and Differentially Private Reward Modelling for Privacy-Preserving RLHF"

# Each paragraph is a list of (text, bold) runs.
PARAGRAPHS = [
    [("Chatbots such as ChatGPT learn to give better answers from human feedback. People are shown two answers "
      "to a question and pick the better one. A small model called a reward model learns from these choices and "
      "gives good answers a higher score, and that score is used to improve the chatbot.", False)],

    [("Problem statement. ", True),
     ("Today this feedback is collected and stored on one central server. That creates a privacy problem: "
      "feedback can reveal what people ask, believe and work on, one large store is a target for leaks and "
      "misuse, and privacy rules make central storage hard, so many people are unwilling to share their "
      "feedback at all. The problem we address is how to design a federated, privacy-preserving RLHF "
      "framework that aligns language models with human feedback through distributed training, without "
      "centralized storage of user feedback.", False)],

    [("Proposed solution. ", True),
     ("We keep the feedback with its owner and share only what the model learns. Our approach uses Federated "
      "Averaging (FedAvg): five clients each hold their own private feedback, train their own copy of the "
      "reward model on it, and send back only the updated model weights, never the data. The server averages "
      "these updates into one improved model, sends it back, and the process repeats for a few rounds.", False)],

    [("To protect even the shared updates, we add differential privacy (DP-SGD) inside every client: each "
      "example's contribution is limited in size and mixed with a little random noise, so nobody can tell "
      "whether any single person's feedback was used. The strength of this protection is measured as a privacy "
      "budget (epsilon) rather than assumed.", False)],

    [("The framework is built on real human-preference data (UltraFeedback) with DistilBERT reward models. "
      "It trains a centralized baseline, a federated model and a federated model with differential privacy, "
      "so the cost of privacy can be measured against the same data, and a demo app lets a user ask a "
      "question and see which of several chatbot answers each model prefers. The result is a working system "
      "in which a reward model is trained without collecting people's feedback in one place.", False)],

    [("Keywords: ", True),
     ("RLHF, reward model, federated learning, FedAvg, differential privacy, DP-SGD, UltraFeedback, DistilBERT.", False)],
]


def set_font(run, size, bold=False, underline=False):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.underline = underline


def main():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.left_margin = sec.right_margin = Inches(1)
    sec.top_margin = sec.bottom_margin = Inches(1)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    set_font(p.add_run(TITLE), 14, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    set_font(p.add_run("ABSTRACT"), 14, bold=True, underline=True)

    for runs in PARAGRAPHS:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(4)
        for text, bold in runs:
            set_font(p.add_run(text), 12, bold=bold)

    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
