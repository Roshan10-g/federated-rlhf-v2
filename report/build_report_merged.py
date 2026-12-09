"""Builds the project report (.docx) in the same layout as the reference fraud-detection report.
Yellow-highlighted text marks values the student must fill in (names, final Colab accuracies)."""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm

TITLE = "Federated and Differentially Private Reward Modelling for Privacy-Preserving RLHF"
doc = Document()

# ---------- base styles ----------
def set_font(style, size=None, bold=None):
    style.font.name = "Times New Roman"
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    if size: style.font.size = Pt(size)
    if bold is not None: style.font.bold = bold

set_font(doc.styles["Normal"], 12)
for n, s in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 12)):
    set_font(doc.styles[n], s, True); doc.styles[n].font.color.rgb = None
    doc.styles[n].paragraph_format.space_before = Pt(12); doc.styles[n].paragraph_format.space_after = Pt(6)
set_font(doc.styles["List Bullet"], 12)
for s in doc.sections:
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.54)

PH = []  # placeholders (for the summary printed at the end)

def runs(p, text, bold=None, size=None):
    """Text with [[placeholder]] markers turned into yellow-highlighted runs."""
    parts = text.split("[[")
    for i, part in enumerate(parts):
        if i == 0:
            segs = [(part, False)]
        else:
            ph, _, rest = part.partition("]]")
            PH.append(ph); segs = [("[" + ph + "]", True), (rest, False)]
        for t, hl in segs:
            if not t: continue
            r = p.add_run(t)
            if bold is not None: r.bold = bold
            if size: r.font.size = Pt(size)
            if hl: r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p

def para(text, align=AL.JUSTIFY, bold=None, size=None, after=6, spacing=1.5, indent=False):
    p = doc.add_paragraph(); p.alignment = align
    p.paragraph_format.space_after = Pt(after); p.paragraph_format.line_spacing = spacing
    if indent: p.paragraph_format.first_line_indent = Cm(1)
    return runs(p, text, bold, size)

def center(text, size=12, bold=True, after=6):
    return para(text, AL.CENTER, bold, size, after, 1.15)

def bullets(items):
    for t in items:
        p = doc.add_paragraph(style="List Bullet"); p.alignment = AL.JUSTIFY
        p.paragraph_format.line_spacing = 1.5; p.paragraph_format.space_after = Pt(3)
        if t.startswith("**"):
            head, _, rest = t[2:].partition("**")
            r = p.add_run(head); r.bold = True; runs(p, rest)
        else:
            runs(p, t)

def h1(t, new_page=True):
    p = doc.add_heading(t, 1)
    if new_page: p.paragraph_format.page_break_before = True
def h2(t): doc.add_heading(t, 2)
def h3(t): doc.add_heading(t, 3)

def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color); tcPr.append(sh)

def table(caption, header, rows, widths=None, size=10.5):
    center(caption, 12, False, 4)
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size)
        shade(c, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; runs(cells[i].paragraphs[0], str(v), size=size)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

def figure(path, caption, width=15):
    p = doc.add_paragraph(); p.alignment = AL.CENTER; p.add_run().add_picture(path, width=Cm(width))
    center(caption, 12, False, 10)

def placeholder_shot(caption):
    t = doc.add_table(rows=1, cols=1); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]; c.text = ""; p = c.paragraphs[0]; p.alignment = AL.CENTER
    runs(p, "\n\n[[Paste screenshot here]]\n\n")
    center(caption, 12, False, 10)

def page_field(par, fmt=None):
    for typ, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        r = par.add_run()
        if typ:
            f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), typ); r._r.append(f)
        else:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = txt; r._r.append(it)

def pgnum(section, fmt, start):
    sectPr = section._sectPr
    pg = sectPr.find(qn("w:pgNumType"))
    if pg is None: pg = OxmlElement("w:pgNumType"); sectPr.append(pg)
    pg.set(qn("w:fmt"), fmt); pg.set(qn("w:start"), str(start))
    section.footer.is_linked_to_previous = False
    fp = section.footer.paragraphs[0]; fp.text = ""; fp.alignment = AL.CENTER; page_field(fp)

# =====================================================================
# COVER PAGE
# =====================================================================
center("PROJECT REPORT", 14, after=2); center("ON", 14, after=2)
center(TITLE, 14, after=14)
center("Submitted in Partial Fulfilment for the Award of the Degree of", 12, False, 8)
center("BACHELOR OF ENGINEERING", 14, after=2); center("IN", 12, after=2)
center("ARTIFICIAL INTELLIGENCE AND MACHINE LEARNING", 14, after=14)
center("Submitted by", 12, False, 6)
center("E. Vamshi (100523729016)", 12, after=2)
center("G. Roshan (100523729018)", 12, after=2)
center("K. Ajay (100523729033)", 12, after=36)
center("DEPARTMENT OF ARTIFICIAL INTELLIGENCE AND MACHINE LEARNING,", 14, after=2)
center("UNIVERSITY COLLEGE OF ENGINEERING (A)", 14, after=2)
center("OSMANIA UNIVERSITY, HYDERABAD - 500 007", 14, after=10)
center("DECEMBER 2026", 14, after=2)

# ---------- front matter section (roman numerals) ----------
sec = doc.add_section(WD_SECTION.NEW_PAGE); pgnum(sec, "lowerRoman", 1)
center("UNIVERSITY COLLEGE OF ENGINEERING (A)", 14, after=2)
center("OSMANIA UNIVERSITY, HYDERABAD - 500 007", 14, after=18)
center("CERTIFICATE", 14, after=12)
para(f"This is to certify that the project work titled “{TITLE}”, submitted by E. Vamshi (Roll No: 100523729016), G. Roshan (Roll No: 100523729018) and "
     "K. Ajay (Roll No: 100523729033), students of the Department of Artificial Intelligence and Machine Learning, University College of "
     "Engineering, Osmania University, in partial fulfilment of the requirements for the award of the degree of Bachelor of Engineering, "
     "is a record of the bonafide work carried out by them during the academic year 2026-2027.")
para("\n\nProf. K. Shyamala\nHead of the Department", AL.RIGHT)

p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
center("DECLARATION", 14, after=12)
para(f"We hereby declare that the project work entitled “{TITLE}” is a record of original work carried out by us in the Department "
     "of Artificial Intelligence and Machine Learning, University College of Engineering, Osmania University, Hyderabad, as part of the requirements "
     "for the award of the degree of Bachelor of Engineering in Artificial Intelligence and Machine Learning.")
para("This work has not been submitted, either in part or in full, to any other university or institution for the award of any degree or "
     "diploma. Wherever the work of others has been used, it has been acknowledged in the references.")
para("\nE. Vamshi (Roll No: 100523729016)\nG. Roshan (Roll No: 100523729018)\nK. Ajay (Roll No: 100523729033)", AL.LEFT)

p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
center("ACKNOWLEDGEMENT", 14, after=12)
para("We would like to thank everyone whose guidance and support helped us finish this project.")
para("We thank Prof. K. Shyamala, Head of the Department of Artificial Intelligence and Machine Learning, and Prof. P. Chandra Sekhar, Principal, "
     "University College of Engineering, Osmania University, for providing the facilities needed to carry out this project and for their "
     "encouragement.")
para("We also thank the faculty members of the department for their suggestions, and our friends and family for their constant support.")

# ---------- ABSTRACT ----------
p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
center("ABSTRACT", 14, after=12).runs[0].underline = True
para("Chatbots such as ChatGPT learn to give better answers from human feedback. People are shown two answers to a question and "
     "pick the better one. A small model called a reward model learns from these choices and gives good answers a higher score, and "
     "that score is used to improve the chatbot.")
bp = para("", AL.JUSTIFY); bp.add_run("Problem statement. ").bold = True
runs(bp, "Today this feedback is collected and stored on one central server. That creates a privacy problem: feedback can reveal what "
     "people ask, believe and work on, one large store is a target for leaks and misuse, and privacy rules make central storage hard, so "
     "many people are unwilling to share their feedback at all. The problem we address is how to design a federated, privacy-preserving "
     "RLHF framework that aligns language models with human feedback through distributed training, without centralized storage of user feedback.")
bp = para("", AL.JUSTIFY); bp.add_run("Proposed solution. ").bold = True
runs(bp, "We keep the feedback with its owner and share only what the model learns. Our approach uses Federated Averaging (FedAvg): five "
     "clients each hold their own private feedback, train their own copy of the reward model on it, and send back only the updated model "
     "weights, never the data. The server averages these updates into one improved model, sends it back, and the process repeats for a few rounds.")
para("To protect even the shared updates, we add differential privacy (DP-SGD) inside every client: each example's contribution is limited "
     "in size and mixed with a little random noise, so nobody can tell whether any single person's feedback was used. The strength of this "
     "protection is measured as a privacy budget (epsilon) rather than assumed.")
para("The framework is built on real human-preference data (UltraFeedback) with DistilBERT reward models. It trains a centralized baseline, "
     "a federated model and a federated model with differential privacy, so the cost of privacy can be measured against the same data, and a "
     "demo app lets a user ask a question and see which of several chatbot answers each model prefers. The result is a working system in "
     "which a reward model is trained without collecting people's feedback in one place.")
kp = para("", AL.LEFT); kr = kp.add_run("Keywords: "); kr.bold = True; kp.add_run("RLHF, reward model, federated learning, FedAvg, differential privacy, DP-SGD, UltraFeedback, DistilBERT.")

# ---------- INDEX ----------
p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
center("INDEX", 14, after=8)
toc = doc.add_paragraph()
for typ, txt in (("begin", None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None), ("end", None)):
    r = toc.add_run()
    if typ:
        f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), typ); r._r.append(f)
    else:
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = txt; r._r.append(it)
    if typ == "separate":
        toc.add_run("Right-click here and choose Update Field (or press F9) to build the index.").italic = True

p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
center("LIST OF FIGURES", 14, after=8)
for a, b in (("Figure 5.1", "Federated training architecture"), ("Figure 5.2", "One DP-SGD step inside a client"), ("Figure 5.3", "Sequence of one federated round"),
                          ("Figure 7.1", "Privacy versus accuracy"), ("Figure 7.2", "Training curves")):
    para(f"{a}\t{b}", AL.LEFT, spacing=1.3, after=2)
p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
center("LIST OF TABLES", 14, after=8)
for a, b in (("Table 2.1", "Summary of the studies reviewed"), ("Table 3.1", "The three reward models compared"),
             ("Table 3.2", "Data used in the experiment"), ("Table 4.1", "Functional requirements"),
             ("Table 4.2", "Hardware requirements"), ("Table 4.3", "Software requirements"),
             ("Table 5.1", "Training settings"), ("Table 5.2", "Noise level and privacy budget"), ("Table 5.3", "Actors and use cases"), ("Table 5.4", "Classes and modules"), ("Table 5.5", "Structure of the data and saved files"),
             ("Table 6.1", "Technology stack"), ("Table 6.2", "Modules of the fedrlhf package"),
             ("Table 7.1", "Levels of testing"), ("Table 7.2", "Unit tests by area"),
             ("Table 7.3", "Test cases (input, expected and actual result)"), ("Table 7.4", "Pipeline check (smoke test) results"), ("Table 7.5", "Final results on the 1,000 test pairs")):
    para(f"{a}\t{b}", AL.LEFT, spacing=1.3, after=2)

# ---------- body section (arabic numerals) ----------
sec = doc.add_section(WD_SECTION.NEW_PAGE); pgnum(sec, "decimal", 1)

# =================== 1. INTRODUCTION ===================
h1("1. INTRODUCTION", new_page=False)
h2("1.1 Overview of the Project")
para("Chatbots such as ChatGPT or Claude are made helpful and safe through a step called RLHF, Reinforcement Learning from Human Feedback. "
     "People are shown two answers to the same question and say which one is better. A reward model learns from these choices to give "
     "good answers a higher score, and that score is then used to steer the chatbot.")
para("The weak point is where the feedback goes. In the normal pipeline every preference is uploaded to a central server and stored there. "
     "This project, Federated RLHF v2, trains the reward model in a different way. The feedback stays with the people who gave it, and only "
     "model updates are shared. We train three reward models on the same real data (centralized, federated and federated with differential "
     "privacy), measure how well each one works, and compare them honestly.")
para("A demo application completes the project. A user types a question, a small language model (Qwen2.5-0.5B-Instruct) writes four answers, "
     "and each reward model shows the score it gives each answer and which one it picks, next to the measured accuracy table.")
h2("1.2 Motivation")
para("Human feedback is personal. A preference such as “I prefer the answer that explains my medical question gently” says something about the "
     "person who gave it. Storing millions of these in one place makes that place a target and makes data-protection rules harder to follow. "
     "Three observations motivated this work:")
bullets(["**Feedback is sensitive. **Preferences can leak topics, opinions and habits of the people who give them.",
         "**Centralizing is not necessary. **Federated learning lets many parties train one model while the data stays where it is.",
         "**Privacy claims need numbers. **Saying that a system is “private” is not enough. Differential privacy gives a measurable "
         "guarantee (ε, δ), and it should be measured against accuracy."])
h2("1.3 Problem Statement")
para("Align language models with human feedback without storing that feedback centrally (problem statement C7). The task is to build and "
     "compare reward models that are trained (a) on pooled data, (b) with the data kept on separate clients, and (c) with the data kept on "
     "clients plus differential privacy, and to measure how much accuracy each level of protection costs.")
h2("1.4 Objectives")
bullets(["To train a centralized reward model on real preference data as a baseline.",
         "To train a federated reward model with five clients using FedAvg, so that raw feedback never leaves a client.",
         "To add per-pair DP-SGD inside each client and measure the privacy budget ε with a standard accountant.",
         "To test several noise levels and pick one on a validation set, not on the test set.",
         "To measure test accuracy with error bars and compare it with simple reference points.",
         "To build a demo application that shows the three models choosing between answers.",
         "To write unit tests so that every important part of the code is checked automatically."])
h2("1.5 Scope of the Project")
para("The project covers data preparation, the three training methods, evaluation, plots and the demo. It trains reward models only. It does "
     "not run DPO or reinforcement learning on the chatbot itself. This was a deliberate choice to keep the study small and measurable, and "
     "DPO can be added later as a separate module. The clients are simulated on one machine, and their data is split randomly (IID).")
h2("1.6 Organisation of the Report")
para("Chapter 2 reviews related work. Chapter 3 analyses the existing and proposed approaches and the data. Chapter 4 lists the requirements. "
     "Chapter 5 explains the design. Chapter 6 describes the implementation and how to run it. Chapter 7 presents testing and results. "
     "Chapter 8 concludes and Chapter 9 suggests future work.")

# =================== 2. LITERATURE SURVEY ===================
h1("2. LITERATURE SURVEY")
para("This chapter reviews the ideas this project builds on: learning from human preferences, federated learning, and differential privacy.")
h2("2.1 Learning from Human Preferences")
para("Christiano et al. [1] showed that a reward model can be learned from human comparisons between pairs of behaviours. Ouyang et al. [2] "
     "applied the same idea to language models in InstructGPT: humans rank model answers, a reward model is trained on the rankings, and the "
     "language model is tuned against it. The reward model is usually trained with the Bradley-Terry model [3], where the chance that answer A "
     "beats answer B is the sigmoid of the difference of their scores. This is the loss used in our project. Rafailov et al. [4] later proposed "
     "DPO, which skips the separate reward model; we leave it as future work.")
para("The data used here is UltraFeedback [5], a large collection of prompts, model answers and quality scores, available in a binarized "
     "chosen/rejected form. It is real data, unlike the small template sentences used in our first version.")
h2("2.2 Federated Learning")
para("McMahan et al. [6] introduced Federated Averaging (FedAvg). Each client trains the model on its own data for a few steps and the server "
     "averages the resulting weights, weighted by how much data each client has. Only weights are sent, never the data. We use FedAvg exactly "
     "in this form.")
h2("2.3 Differential Privacy in Deep Learning")
para("Dwork and Roth [7] define differential privacy: the output of a computation should barely change if any one person's record is added or "
     "removed. Abadi et al. [8] made this practical for neural networks with DP-SGD, which clips each example's gradient and adds Gaussian "
     "noise. Mironov [9] introduced Rényi differential privacy, a tighter way to track the total privacy spent over many steps, and Opacus "
     "[10] implements both DP-SGD and this accounting for PyTorch. We use the Opacus accountant to report ε.")
h2("2.4 Models Used")
para("DistilBERT [11] is a smaller, faster version of BERT that keeps most of its accuracy; we use it as the reward model backbone. Qwen2.5 "
     "[12] is a family of open language models; the 0.5B instruct version generates the answers in our demo.")
h2("2.5 Summary of Related Work")
table("Table 2.1: Summary of the studies reviewed", ["Ref.", "Work", "Main idea", "Used in this project"],
      [["[1]", "Christiano et al.", "Reward learned from human comparisons", "Pairwise preference setup"],
       ["[2]", "Ouyang et al.", "RLHF for language models", "Motivation and context"],
       ["[3]", "Bradley and Terry", "Probability model for paired comparisons", "Training loss"],
       ["[5]", "Cui et al.", "UltraFeedback preference data", "Training and test data"],
       ["[6]", "McMahan et al.", "FedAvg", "Federated training"],
       ["[8]", "Abadi et al.", "DP-SGD", "Per-pair clipping and noise"],
       ["[9]", "Mironov", "Renyi differential privacy", "Privacy accounting"],
       ["[10]", "Yousefpour et al.", "Opacus library", "Epsilon calculation"]], [1.3, 3.3, 6.2, 4.8])
h2("2.6 Research Gap")
para("Federated learning and differential privacy are well studied, and so is reward modelling. Fewer small, reproducible studies put them "
     "together on real preference data and report the cost of privacy with measured numbers. Our first version used synthetic data and an "
     "invented privacy formula. This version fills that gap with real data, a standard accountant and a fair side-by-side comparison.")

# =================== 3. SYSTEM ANALYSIS ===================
h1("3. SYSTEM ANALYSIS")
h2("3.1 Existing System")
para("In the usual RLHF pipeline, feedback from many people is collected into one dataset on one server, and the reward model is trained there.")
para("Limitations of the existing approach:")
bullets(["All raw feedback sits in one place, which is a privacy and security risk.",
         "Users who do not want to share their opinions may simply not give feedback.",
         "Rules about personal data make central collection hard in some settings.",
         "Claims of privacy are often not backed by a measured guarantee."])
h2("3.2 Proposed System")
para("The proposed system trains the reward model without collecting the feedback. Three models are trained from the same starting weights and "
     "the same trainable layers, so the comparison is fair.")
table("Table 3.1: The three reward models compared", ["Model", "How it is trained", "Raw feedback leaves the user?"],
      [["Centralized", "All pairs pooled on one server, 3 epochs", "Yes (baseline)"],
       ["Federated", "5 clients train locally, server averages weights (FedAvg), 3 rounds", "No"],
       ["Federated + DP", "Same as federated, plus DP-SGD in every client", "No, and every update is clipped and noised"]],
      [3.2, 8.0, 4.4])
para("Advantages of the proposed system:")
bullets(["Raw feedback stays with its owner.", "The privacy level is measured as ε, not just claimed.",
         "The three methods are compared on identical data and identical layers.",
         "Results include error bars and simple reference points, so they can be judged honestly."])
h2("3.3 Dataset Analysis")
para("The data is HuggingFaceH4/ultrafeedback_binarized. Each record has a prompt, a chosen answer and a rejected answer. A pair is dropped if "
     "either answer is empty, the two answers are identical, or the chosen answer scored less than 1 point higher than the rejected one. "
     "Duplicate prompts are removed, and prompts that appear in the test set never appear in training.")
table("Table 3.2: Data used in the experiment", ["Split", "Pairs", "Purpose"],
      [["Train", "5,000", "Split at random into 5 client shards of 1,000 (centralized uses all 5,000)"],
       ["Validation", "500", "Choose the DP noise level and monitor training"],
       ["Test", "1,000", "Final accuracy, used only once at the end"]], [3.0, 2.5, 10.1])
h2("3.4 Feasibility Study")
h3("3.4.1 Technical Feasibility")
para("All tools are open source: Python, PyTorch, Hugging Face Transformers and Datasets, Opacus and Gradio. Training needs a GPU, and a free "
     "Colab T4 is enough (about 40 minutes). The code can also be checked on an ordinary laptop with a small smoke run.")
h3("3.4.2 Economic Feasibility")
para("No paid software or hosted models are used. The only cost is computing time, which the free Colab tier covers.")
h3("3.4.3 Ethical Considerations")
para("The data is a public research dataset, so no private user data is handled. The project is itself about protecting such data. We state "
     "clearly that the clients are simulated, and that differential privacy gives a bound on leakage, not absolute secrecy.")

# =================== 4. SRS ===================
h1("4. SYSTEM REQUIREMENT SPECIFICATION")
h2("4.1 Purpose and Intended Users")
para("The system trains and compares reward models under different privacy settings and lets a user see the models at work. Its intended users "
     "are students and researchers interested in privacy-preserving alignment.")
h2("4.2 Functional Requirements")
table("Table 4.1: Functional requirements", ["ID", "Requirement"],
      [["FR1", "Load, clean and split the preference data, and shard the training data across 5 clients."],
       ["FR2", "Train a centralized reward model with the Bradley-Terry loss."],
       ["FR3", "Train a federated model with FedAvg, sending only trainable weights."],
       ["FR4", "Train a federated model with DP-SGD and report ε for each noise level."],
       ["FR5", "Choose the noise level on the validation set and evaluate once on the test set."],
       ["FR6", "Save models, results.json and plots."],
       ["FR7", "Let a user ask a question and see 4 generated answers scored by the 3 models."],
       ["FR8", "Show the accuracy table and plots in the app."]], [1.6, 14.0])
h2("4.3 Non-Functional Requirements")
bullets(["**Reproducibility: **a fixed seed and one config file record every setting in results.json.",
         "**Fairness of comparison: **all models share the same start weights and trainable layers.",
         "**Maintainability: **each step (data, model, training, privacy, federated, evaluation) is its own module.",
         "**Testability: **unit tests run in seconds without downloads.",
         "**Portability: **runs on Windows, macOS and Linux with the same commands."])
h2("4.4 Hardware Requirements")
table("Table 4.2: Hardware requirements", ["Item", "Training", "Demo app"],
      [["Processor", "Any modern CPU", "Any modern CPU"], ["GPU", "NVIDIA T4 (free Colab) recommended", "Optional (CPU works)"],
       ["RAM", "8 GB or more", "8 GB or more"], ["Disk", "About 5 GB free", "About 3 GB free"]], [3.6, 7.0, 5.0])
h2("4.5 Software Requirements")
table("Table 4.3: Software requirements", ["Software", "Purpose"],
      [["Python 3.10 or later", "Language"], ["PyTorch 2.3+", "Model training"], ["Transformers 4.40+, Datasets 2.18+", "DistilBERT, Qwen, data loading"],
       ["Opacus 1.4+", "Privacy accounting (epsilon)"], ["Gradio 4+", "Demo user interface"],
       ["NumPy, Matplotlib, tqdm", "Numerics, plots, progress bars"], ["pytest", "Unit tests"]], [6.4, 9.2])
h2("4.6 Constraints and Assumptions")
bullets(["Clients are simulated one after another on a single machine.",
         "Client data is split at random (IID); real clients would have different data.",
         "Only the top 2 transformer blocks and the reward head are trained (14.8M of 67M parameters).",
         "The reward models rank answers; they do not change the chatbot."])

# =================== 5. DESIGN ===================
h1("5. SYSTEM DESIGN")
h2("5.1 System Architecture")
para("Five clients each hold their own shard of the training data. In every round the server sends the current global weights to the clients, "
     "each client trains on its own pairs, and the server averages the returned weights, weighted by client size, into a new global model.")
figure("figures/fig_architecture.png", "Figure 5.1: Federated training architecture")
h2("5.2 Reward Model")
para("The reward model is distilbert-base-uncased with a linear head that outputs one number. The input is the prompt followed by the answer "
     "([CLS] prompt [SEP] answer [SEP]), cut to 384 tokens, with the prompt limited to 128 tokens so that the answer always has room. For a pair, "
     "the model scores both answers and the Bradley-Terry loss is -log σ(r_chosen - r_rejected), which is small when the chosen answer "
     "scores higher. The same encoding is used in training and in the app.")
h2("5.3 Federated Training")
para("Every model starts from the same initial weights. In each of 3 rounds, each client loads the global weights, trains for 1 local epoch on "
     "its 1,000 pairs, and returns only its trainable weights. The server computes a weighted average, with weights proportional to client "
     "size. Frozen weights never travel. The centralized model sees the same data for 3 epochs, so every model gets the same amount of training.")
table("Table 5.1: Training settings", ["Setting", "Value"],
      [["Base model", "distilbert-base-uncased (67M parameters)"], ["Trainable", "Last 2 transformer blocks + head (14.8M)"],
       ["Batch size / learning rate (plain)", "16 / 3e-5"], ["Rounds x local epochs", "3 x 1"], ["Clients", "5 (1,000 pairs each)"],
       ["Seed", "42"], ["Communication", "About 59 MB per client per round (fp32)"]], [6.8, 8.8])
h2("5.4 Differential Privacy with DP-SGD")
para("Inside each client, training uses DP-SGD. A batch is chosen by Poisson sampling, so each pair joins independently with a small "
     "probability. The gradient of every pair is computed separately and clipped to an L2 norm of 1.0, so no single pair can move the model by "
     "more than that. The clipped gradients are summed, Gaussian noise with standard deviation σ x 1.0 is added, and the result is divided by "
     "the expected batch size.")
figure("figures/fig_dpsgd.png", "Figure 5.2: One DP-SGD step inside a client")
para("The Opacus RDP accountant converts the noise level, the sampling rate and the number of steps into the privacy budget ε over all rounds, "
     "with δ = 10^-4 (below one divided by the 1,000 pairs per client). Three noise levels are tried, and we pick the most accurate one with "
     "ε at most 8, judged on the validation set.")
table("Table 5.2: Noise level and privacy budget", ["Noise multiplier σ", "ε (δ = 10^-4)", "Meaning"],
      [["0.6", "7.86", "Weakest privacy, least noise"], ["1.0", "2.15", "Medium"], ["1.5", "0.94", "Strongest privacy, most noise"]], [4.2, 4.2, 7.2])
h3("Why DP-SGD inside the client?")
para("A simpler idea is to clip each client's whole update and add noise at the server. With only five clients, that noise has to hide an "
     "entire client, and spread over about 15 million weights it either buries the learning or has to be so small that ε means nothing. "
     "DP-SGD protects each individual preference instead. It gives a real (ε, δ) guarantee and still leaves a usable model, and the "
     "server only ever sees clipped, noised updates.")
h2("5.5 Evaluation Design")
para("The main metric is test accuracy: the share of pairs in which the chosen answer gets the higher score (a tie counts as half). It is "
     "reported with a 95 % margin of error. Two reference points are added: the untrained model, and a rule that always picks the longer "
     "answer. Communication cost per client per round is also reported.")
h2("5.6 User Interface Design")
para("The Gradio app has two tabs. The Ask tab takes a question, shows four answers written by Qwen, and for each reward model the score of "
     "each answer and its pick. The Results tab shows the accuracy table, the privacy-versus-accuracy chart and the training curves.")


h2("5.7 UML Views")
h3("Use cases")
para("The system has two human actors and two simulated ones. The researcher configures and runs experiments and reads the results; the demo user "
     "asks a question and compares what each reward model prefers. The client and the server are simulated inside one process.")
table("Table 5.3: Actors and use cases", ["Actor", "Use cases"],
      [["Researcher", "Configure an experiment; run training (Colab or script); run the smoke test; run the unit tests; read the accuracy table and plots"],
       ["Demo user", "Ask a question; view four generated answers; view each reward model's scores and pick; open the Results tab"],
       ["Client (simulated)", "Train locally on its own shard; send trainable weights only; add DP noise when privacy is on"],
       ["Server (simulated)", "Hold the global weights; run FedAvg; evaluate on the validation set"]], [3.6, 12.0])
h3("Class view")
para("The package has two classes, Client and Server, and otherwise small single-purpose modules.")
table("Table 5.4: Classes and modules", ["Class / module", "Responsibility"],
      [["Client (federated.py)", "Holds one shard. local_update() loads the global weights, trains (plain or DP) and returns the trainable weights, the number of pairs and a log entry."],
       ["Server (federated.py)", "Holds the global trainable weights. aggregate() applies weighted FedAvg and keeps frozen weights from the initial model."],
       ["config.py", "DEFAULTS and SMOKE settings. make_config() rejects unknown keys."],
       ["data.py / encoding.py", "Cleaning, de-duplication, splitting and sharding; (prompt, answer) to token ids, shared with the app."],
       ["model.py / privacy.py", "Reward model and Bradley-Terry loss; per-pair clipping, noise and the epsilon accountant."],
       ["evaluation.py / pipeline.py", "Accuracy with a 95 % margin and the length baseline; the whole experiment, one method per step."]], [4.6, 11.0])
h3("Sequence view")
para("Figure 5.3 shows one round for a client with privacy switched on. The raw pairs never leave the client; only the clipped and noised "
     "trainable weights go to the server, which averages them and checks the result on the validation set.")
figure("sequence.png", "Figure 5.3: Sequence of one federated round", 14)
h2("5.8 Data Design")
para("The system has no database. Its persistent data are the preference records and the files written by a training run.")
table("Table 5.5: Structure of the data and saved files", ["Record / file", "Fields and meaning"],
      [["Preference pair", "prompt (cut to 128 tokens), chosen answer, rejected answer. Pairs are dropped if empty, identical, or if the chosen answer did not score at least 1 point higher."],
       ["results.json", "config (every setting run); test (accuracy, 95 % margin, loss per model, plus noise multiplier, ε and δ for the DP model); dp_sweep (ε, validation and test accuracy per noise level, selected flag); curves; per-client logs; communication cost; timings."],
       ["centralized.pt, federated.pt, federated_dp.pt", "fp16 model weights."],
       ["base/", "Tokenizer and model configuration needed to rebuild the models in the app."],
       ["training_curves.png, privacy_vs_accuracy.png", "Plots shown in the Results tab."]], [5.2, 10.4])

# =================== 6. IMPLEMENTATION ===================
h1("6. SYSTEM IMPLEMENTATION")
h2("6.1 Development Environment and Technologies")
table("Table 6.1: Technology stack", ["Layer", "Technology"],
      [["Language", "Python 3.11"], ["Deep learning", "PyTorch, Hugging Face Transformers"], ["Data", "Hugging Face Datasets (UltraFeedback)"],
       ["Privacy", "Opacus (RDP accountant), custom per-pair DP-SGD"], ["Reward model", "DistilBERT + 1-number head"],
       ["Answer generator", "Qwen2.5-0.5B-Instruct"], ["Interface", "Gradio"], ["Training platform", "Google Colab (T4 GPU)"],
       ["Testing", "pytest"]], [4.6, 11.0])
h2("6.2 Code Organisation")
para("The project is one Python package, fedrlhf, plus scripts, a notebook, the app and tests. Every setting is in one place (config.py), "
     "so results.json records exactly what was run.")
table("Table 6.2: Modules of the fedrlhf package", ["Module", "Responsibility"],
      [["config.py", "All settings, smoke-test settings, validation of unknown keys"],
       ["data.py", "Load, clean, deduplicate and split UltraFeedback; shard across clients"],
       ["encoding.py", "Turn (prompt, answer) into DistilBERT inputs; shared with the app"],
       ["model.py", "Reward model, Bradley-Terry loss, scoring, loading saved models"],
       ["training.py", "Normal mini-batch training"],
       ["privacy.py", "DP-SGD (per-pair clipping, noise) and the epsilon accountant"],
       ["federated.py", "Client, Server, FedAvg and the round loop"],
       ["evaluation.py", "Pairwise accuracy, error bars and baselines"],
       ["plots.py", "Training curves and the privacy-versus-accuracy chart"],
       ["pipeline.py", "The whole experiment, one method per step"]], [3.6, 12.0])
h2("6.3 Implementation of the Main Parts")
h3("6.3.1 FedAvg")
para("The server keeps the global weights. After each round it replaces them with the average of the client updates, weighted by the number of "
     "pairs each client holds. Clients return only parameters that require gradients, which keeps messages small and keeps frozen layers identical "
     "on every client. The following listing shows the idea.")
for line in ["def fedavg(updates):          # updates = [(weights, n_pairs), ...]",
             "    total = sum(n for _, n in updates)",
             "    return {k: sum(w[k] * (n / total) for w, n in updates) for k in updates[0][0]}"]:
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(0); p.paragraph_format.left_indent = Cm(1)
    r = p.add_run(line); r.font.name = "Courier New"; r.font.size = Pt(10)
doc.add_paragraph()
h3("6.3.2 DP-SGD")
para("For every sampled pair the code computes the gradient on its own, measures its norm and scales it down if it exceeds the clip value. "
     "The clipped gradients are summed and Gaussian noise is added before the optimizer step. A pair whose gradient is not finite counts as a "
     "zero gradient, so the sensitivity bound still holds.")
h3("6.3.3 Choosing the Noise Level")
para("Each noise level is trained as its own federated run. Its ε comes from the accountant, and its accuracy is measured on the validation "
     "set. The most accurate level with ε at most 8 is selected, and only that model is evaluated on the test set for the final table.")
h2("6.4 Procedure to Execute the System")
h3("6.4.1 Setup")
for s in ["Open a terminal in the project folder.", "Create and activate a virtual environment: python -m venv .venv, then .venv\\Scripts\\activate (Windows).",
          "Install the packages: pip install -r requirements.txt."]:
    p = doc.add_paragraph(s, style="List Number"); p.paragraph_format.line_spacing = 1.5
h3("6.4.2 Training")
para("Upload notebooks/train_reward_models.ipynb to Google Colab, set the runtime to a T4 GPU and run all cells (about 40 minutes). The "
     "downloaded artifacts.zip is unzipped into a folder named artifacts/. It holds centralized.pt, federated.pt, federated_dp.pt, the base/ "
     "tokenizer folder, results.json and the two plots. On a machine with a GPU, python scripts/train.py does the same. "
     "python scripts/train.py --smoke checks the code on a laptop CPU in a few minutes (the numbers are not meaningful).")
h3("6.4.3 Testing and the demo")
para("Run python -m pytest tests -q for the 31 unit tests. Start the demo with python app/app.py and open http://127.0.0.1:7860. "
     "Set the ARTIFACTS variable to load another folder, and PORT if 7860 is taken. On a laptop CPU one question takes about 1 to 2 minutes.")

# =================== 7. TESTING AND RESULTS ===================
h1("7. SYSTEM TESTING AND RESULTS")
h2("7.1 Testing Strategy")
para("Testing checks that each part behaves as specified. Small parts are tested by unit tests, and the whole pipeline is checked by a quick "
     "end-to-end smoke run.")
table("Table 7.1: Levels of testing", ["Level", "What is checked", "How"],
      [["Unit", "Data cleaning, encoding, FedAvg, clipping, noise, epsilon, training", "pytest (31 tests)"],
       ["Integration", "Plain, federated and DP training learn a toy task", "pytest"],
       ["End to end", "Whole experiment runs and writes all files", "scripts/train.py --smoke"]], [3.0, 8.0, 4.6])
h2("7.2 Unit Tests")
para("All 31 tests pass in about 5 seconds and need no downloads.")
table("Table 7.2: Unit tests by area", ["Area", "What the tests confirm"],
      [["Data (test_data.py)", "Bad pairs are dropped, good pairs kept, duplicates removed, test prompts never enter training, shards are disjoint, complete and balanced"],
       ["Encoding (test_encoding.py)", "Input layout is [CLS] prompt [SEP] answer [SEP]; long prompts are cut and the answer fills the rest; padding and masks are correct"],
       ["Federated (test_federated.py)", "FedAvg is weighted by client size; identical updates change nothing; clients send only trainable weights; frozen weights are kept; rounds learn a separable task"],
       ["Privacy (test_privacy.py)", "Clipping only shrinks large gradients; noise has standard deviation σ x clip; more noise gives smaller ε; more rounds spend more privacy; DP training updates only trainable weights"],
       ["Model and evaluation (test_model_and_eval.py)", "Loss equals ln 2 when scores tie; lower layers are frozen; ties count as half; length baseline works; plain training learns; unknown config keys are rejected"]],
      [4.6, 11.0], 10)

para("Table 7.3 lists the main test cases with their input, expected result and actual result.")
table("Table 7.3: Test cases (input, expected and actual result)", ["ID", "Input", "Expected result", "Actual"],
      [["T1", "Pairs that are empty, identical or low-margin", "Pair is dropped", "Pass"],
       ["T2", "Duplicate prompts and test prompts", "Deduplicated; test prompts excluded from training", "Pass"],
       ["T3", "Too few pairs available", "Fails with a clear error", "Pass"],
       ["T4", "5,000 pairs split into clients", "Shards are disjoint, complete and balanced", "Pass"],
       ["T5", "Prompt and answer", "Layout is [CLS] prompt [SEP] answer [SEP]", "Pass"],
       ["T6", "Very long prompt", "Prompt is cut and the answer fills the rest", "Pass"],
       ["T7", "Updates from clients of different size", "FedAvg is weighted by client size", "Pass"],
       ["T8", "Client update", "Contains only trainable weights", "Pass"],
       ["T9", "Separable toy task, several rounds", "Federated model learns the task", "Pass"],
       ["T10", "Tied scores", "Loss is ln 2; counted as half correct", "Pass"],
       ["T11", "set_trainable(top2)", "Lower layers frozen, top layers and head trainable", "Pass"],
       ["T12", "Unknown config key", "Rejected with an error", "Pass"],
       ["T13", "Gradient larger than the clip norm", "Scaled down to the clip norm; small ones unchanged", "Pass"],
       ["T14", "Noise added", "Standard deviation equals sigma x clip", "Pass"],
       ["T15", "Higher noise multiplier / more rounds", "Epsilon gets smaller / larger", "Pass"],
       ["T16", "DP training", "Updates only trainable weights", "Pass"]], [1.4, 5.4, 7.0, 1.8], 10)
h2("7.3 Pipeline Check (Smoke Test)")
para("To confirm that the full pipeline runs, we executed it on a tiny configuration (40 training, 16 validation and 24 test pairs, 1 to 2 rounds) "
     "on a CPU. Table 7.4 shows what it produced. With only 24 test pairs the margin of error is about 19 points, so these numbers prove that the "
     "pipeline works but say nothing about model quality.")
table("Table 7.4: Pipeline check (smoke test) results", ["Model", "Test accuracy (n = 24)", "95 % margin", "ε"],
      [["Untrained", "62.5 %", "±19.4", "-"], ["Longer-answer rule", "50.0 %", "±20.0", "-"], ["Centralized", "66.7 %", "±18.9", "-"],
       ["Federated", "62.5 %", "±19.4", "-"], ["Federated + DP (σ = 1.5)", "62.5 %", "±19.4", "3.56 (tiny run)"]], [5.2, 4.2, 3.0, 3.2])
h2("7.4 Final Results")
para("Table 7.5 gives the results of the full run on the 1,000 test pairs (Colab, T4 GPU).")
table("Table 7.5: Final results on the 1,000 test pairs", ["Model", "Test accuracy", "95 % margin", "ε"],
      [["Untrained", "49.5 %", "±3.1", "-"], ["Longer-answer rule", "59.8 %", "±3.0", "-"],
       ["Centralized", "65.5 %", "±3.0", "-"], ["Federated", "64.1 %", "±3.0", "-"],
       ["Federated + DP (chosen σ = 0.6)", "51.8 %", "±3.1", "7.86"]], [5.6, 3.6, 3.2, 3.2])
figure("figures/privacy_vs_accuracy.png", "Figure 7.1: Privacy versus accuracy", 14)
figure("figures/training_curves.png", "Figure 7.2: Training curves", 14)
h2("7.5 Discussion")
bullets(["**Centralized versus federated. **The gap between the two shows what federation costs when the data is split evenly. Here they are close: 65.5 % centralized against 64.1 % federated, a difference smaller than the ±3 point margin of error, so federation cost little accuracy.",
         "**Cost of privacy. **Lower ε means more noise. The privacy-versus-accuracy chart shows how accuracy changes as ε falls from about 7.9 to about 0.9. In our run the private model reached only 51.8 % at ε = 7.86 and 50.8 % and 50.0 % at ε = 2.15 and 0.94, close to the untrained model (49.5 %) and below the longer-answer rule (59.8 %), so at these noise levels privacy cost most of the accuracy.",
         "**Reference points. **A model that does not beat the untrained model and the longer-answer rule has not learned useful preferences.",
         "**Communication. **Each client sends about 59 MB per round, because only 14.8M weights travel instead of the full model."])
h2("7.6 Limitations")
bullets(["Clients are simulated and their data is split evenly at random; real feedback would be uneven (non-IID).",
         "Only the top two blocks of a small model are trained.",
         "The reward models rank answers; they do not yet change the chatbot.",
         "Differential privacy bounds leakage, it is not absolute secrecy, and the guarantee holds for the training procedure as implemented.",
         "Results come from one run with one seed."])

# =================== 8-9 ===================
h1("8. CONCLUSION")
para("This project trained and compared three reward models on real UltraFeedback preferences: centralized, federated and federated with "
     "differential privacy. The federated models keep every raw preference with its owner, and the private version adds per-pair clipping and "
     "noise with a measured ε. All three were built from the same weights and layers, evaluated on the same 1,000 test pairs, and checked "
     "against simple reference points, so the comparison is fair.")
para("Compared with our first version, which used 500 template sentences and an invented privacy formula, this version uses real data, a standard "
     "accountant, measured curves, error bars and 31 unit tests. It shows that human-feedback models can be trained without centralizing the "
     "feedback, and that the price of stronger privacy can be measured instead of guessed. In our run, federated training matched centralized training within the margin of error (64.1 % against 65.5 %), while the differentially private model stayed near chance (51.8 %), so a better balance of noise, data size and training length remains open work.")
h1("9. FUTURE SCOPE")
bullets(["**DPO or RLHF on the chatbot. **Use the reward models, or the same federated idea, to actually tune a language model.",
         "**Non-IID clients. **Give clients different topics and sizes to mimic real users.",
         "**More clients and rounds. **Study how accuracy and ε change with scale.",
         "**Secure aggregation. **Hide individual client updates from the server as well.",
         "**Larger reward models. **Train more layers or a bigger backbone.",
         "**Several seeds. **Report averages and spread over repeated runs."])

h1("REFERENCES")
refs = [
 "P. Christiano, J. Leike, T. Brown, M. Martic, S. Legg, and D. Amodei, “Deep reinforcement learning from human preferences,” in Advances in Neural Information Processing Systems (NeurIPS), 2017.",
 "L. Ouyang et al., “Training language models to follow instructions with human feedback,” in Advances in Neural Information Processing Systems (NeurIPS), 2022.",
 "R. A. Bradley and M. E. Terry, “Rank analysis of incomplete block designs: I. The method of paired comparisons,” Biometrika, vol. 39, no. 3/4, pp. 324-345, 1952.",
 "R. Rafailov, A. Sharma, E. Mitchell, S. Ermon, C. D. Manning, and C. Finn, “Direct preference optimization: Your language model is secretly a reward model,” in Advances in Neural Information Processing Systems (NeurIPS), 2023.",
 "G. Cui et al., “UltraFeedback: Boosting language models with high-quality feedback,” arXiv:2310.01377, 2023.",
 "B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas, “Communication-efficient learning of deep networks from decentralized data,” in Proc. AISTATS, 2017.",
 "C. Dwork and A. Roth, “The algorithmic foundations of differential privacy,” Foundations and Trends in Theoretical Computer Science, vol. 9, no. 3-4, pp. 211-407, 2014.",
 "M. Abadi et al., “Deep learning with differential privacy,” in Proc. ACM Conference on Computer and Communications Security (CCS), 2016.",
 "I. Mironov, “Rényi differential privacy,” in Proc. IEEE Computer Security Foundations Symposium (CSF), 2017.",
 "A. Yousefpour et al., “Opacus: User-friendly differential privacy library in PyTorch,” arXiv:2109.12298, 2021.",
 "V. Sanh, L. Debut, J. Chaumond, and T. Wolf, “DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter,” arXiv:1910.01108, 2019.",
 "Qwen Team, “Qwen2.5 technical report,” arXiv:2412.15115, 2024.",
 "A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in Advances in Neural Information Processing Systems (NeurIPS), 2019.",
 "T. Wolf et al., “Transformers: State-of-the-art natural language processing,” in Proc. EMNLP: System Demonstrations, 2020.",
 "A. Abid et al., “Gradio: Hassle-free sharing and testing of ML models in the wild,” arXiv:1906.02569, 2019.",
]
for i, r in enumerate(refs, 1):   # small print (10 pt, tight spacing) so the list stays compact
    p = para(f"[{i}]\t{r}", AL.JUSTIFY, size=10, spacing=1.0, after=3)
    p.paragraph_format.left_indent = Cm(1.0); p.paragraph_format.first_line_indent = Cm(-1.0)

# ---------- THANK YOU (last page) ----------
p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
p.paragraph_format.space_before = Pt(220)
center("THANK YOU", 32, after=6)

# update fields (index) when Word opens the file
st = doc.settings.element; uf = OxmlElement("w:updateFields"); uf.set(qn("w:val"), "true"); st.append(uf)

out = "Project_Report_Final.docx"
doc.save(out)
print("saved", out, "| placeholders:", len(PH))
