const pptxgen = require("pptxgenjs");
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "Federated RLHF v2";

const NAVY = "0B2545", TEAL = "13A89E", AMBER = "F4A261", RED = "D64550", INK = "1F2A37",
      MUTED = "5B6B7B", LIGHT = "F3F8FB", WHITE = "FFFFFF", PALE_T = "DDF3F0", PALE_A = "FDEBD8", PALE_R = "FBE3E5", PALE_N = "E3EAF4";
const HEAD = "Cambria", BODY = "Calibri";

// ---------- helpers ----------
function title(s, text, dark) {
  s.addText(text, { x: 0.5, y: 0.3, w: 9, h: 0.7, fontFace: HEAD, fontSize: 32, bold: true,
    color: dark ? WHITE : NAVY, margin: 0, valign: "middle", isTextBox: true });
}
function box(s, x, y, w, h, text, o = {}) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08,
    fill: { color: o.fill || PALE_N }, line: { color: o.line || o.fill || PALE_N, width: o.lw || 1 } });
  s.addText(text, { x, y, w, h, fontFace: BODY, fontSize: o.size || 14, bold: !!o.bold, color: o.color || INK,
    align: o.align || "center", valign: "middle", margin: 0.06, isTextBox: true });
}
function arrow(s, x1, y1, x2, y2, color) {
  s.addShape(pres.ShapeType.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipV: y2 < y1, flipH: x2 < x1, line: { color: color || MUTED, width: 2, endArrowType: "triangle" } });
}
function label(s, text, x, y, w, h, o = {}) {
  s.addText(text, { x, y, w, h, fontFace: o.face || BODY, fontSize: o.size || 14, color: o.color || INK, bold: !!o.bold,
    italic: !!o.italic, align: o.align || "left", valign: o.valign || "top", margin: 0, isTextBox: true });
}
function bullets(s, items, x, y, w, h, size, color) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 } })),
    { x, y, w, h, fontFace: BODY, fontSize: size || 16, color: color || INK, valign: "top", margin: 0, isTextBox: true });
}
function bg(s, c) { s.background = { color: c }; }

// ---------- 1. Title ----------
let s = pres.addSlide(); bg(s, NAVY);
s.addText("Federated RLHF for\nPrivacy-Preserving LLM Alignment", { x: 0.6, y: 0.9, w: 8.8, h: 1.5, fontFace: HEAD, fontSize: 38, bold: true, color: WHITE, margin: 0, valign: "middle", isTextBox: true });
s.addText("Aligning language models with human feedback\nwithout centralized storage of user feedback", { x: 0.6, y: 2.55, w: 8.8, h: 1.0, fontFace: BODY, fontSize: 22, color: "CADCFC", margin: 0, isTextBox: true });
// motif: three linked dots
[0, 1, 2].forEach(i => s.addShape(pres.ShapeType.ellipse, { x: 0.6 + i * 0.55, y: 3.85, w: 0.35, h: 0.35, fill: { color: [TEAL, AMBER, WHITE][i] }, line: { color: [TEAL, AMBER, WHITE][i] } }));
label(s, "Problem statement C7  |  Federated learning + Differential privacy", 0.6, 4.7, 8.8, 0.4, { size: 14, color: "9FB3C8" });
s.addNotes("Introduce the project: privacy-preserving alignment. We train the model that scores answers (a reward model) without putting everyone's feedback on one server, and we add differential privacy so even the shared updates reveal little.");

// ---------- 2. Problem ----------
s = pres.addSlide(); bg(s, LIGHT); title(s, "The problem: feedback is personal");
["User A", "User B", "User C", "User D"].forEach((u, i) => {
  box(s, 0.5, 1.3 + i * 0.85, 1.5, 0.6, u, { fill: PALE_A, size: 14 });
  arrow(s, 2.0, 1.6 + i * 0.85, 3.3, 2.75, AMBER);
});
box(s, 3.3, 1.9, 2.3, 1.7, "Central server\nall feedback stored in one place", { fill: PALE_R, line: RED, lw: 2, size: 15, bold: true });
label(s, "Today's RLHF", 3.3, 3.7, 2.3, 0.3, { size: 12, color: MUTED, align: "center", italic: true });
bullets(s, ["Feedback shows what people ask and believe", "One big store is a target for leaks and misuse", "People hold back honest feedback", "Privacy rules make central storage hard"], 6.2, 1.4, 3.3, 3.2, 16);
label(s, "RLHF = learning from humans choosing the better of two answers", 0.5, 4.6, 9, 0.3, { size: 12, color: MUTED, italic: true });
s.addText([{ text: "Problem statement: ", options: { bold: true, color: TEAL } },
  { text: "design a federated, privacy-preserving RLHF framework that aligns LLMs through distributed training, without centralized storage of user feedback." }],
  { x: 0.5, y: 4.95, w: 9, h: 0.55, fontFace: BODY, fontSize: 13, color: NAVY, margin: 0, valign: "top", isTextBox: true });
s.addNotes("RLHF means people pick the better answer and a reward model learns from it. Normally all those picks are pooled on one server. That is a privacy risk. Our problem statement: build a federated, privacy-preserving RLHF framework so alignment happens without centralized storage of user feedback.");

// ---------- 3. Idea ----------
s = pres.addSlide(); bg(s, WHITE); title(s, "Our idea: train without collecting");
label(s, "Keep the feedback with its owner. Share only model updates. Add noise so even updates reveal little.", 0.5, 1.1, 9, 0.6, { size: 17, color: MUTED });
const cards = [
  ["1  Centralized", "All pairs pooled on one server", "Baseline. No privacy.", PALE_R, RED],
  ["2  Federated", "5 clients train locally, server averages (FedAvg)", "Raw feedback never leaves.", PALE_T, TEAL],
  ["3  Federated + DP", "Same, plus clipping and noise (DP-SGD)", "Measured privacy budget ε.", PALE_A, AMBER],
];
cards.forEach((c, i) => {
  const x = 0.5 + i * 3.1;
  s.addShape(pres.ShapeType.roundRect, { x, y: 1.95, w: 2.9, h: 2.9, rectRadius: 0.1, fill: { color: c[3] }, line: { color: c[4], width: 2 } });
  label(s, c[0], x + 0.2, 2.1, 2.5, 0.5, { size: 20, bold: true, face: HEAD, color: NAVY });
  label(s, c[1], x + 0.2, 2.8, 2.5, 1.0, { size: 15 });
  label(s, c[2], x + 0.2, 3.95, 2.5, 0.7, { size: 15, bold: true, color: c[4] === AMBER ? "B5651D" : c[4] });
});
s.addNotes("Three models trained on the same data and same layers so the comparison is fair.");

// ---------- 4. Input data ----------
s = pres.addSlide(); bg(s, LIGHT); title(s, "Input: real preference data");
label(s, "UltraFeedback: each record = a prompt, a chosen answer, a rejected answer", 0.5, 1.1, 9, 0.4, { size: 16, color: MUTED });
[["5,000", "training pairs\n(5 clients x 1,000)", TEAL], ["500", "validation pairs\npick the noise level", AMBER], ["1,000", "test pairs\nfinal accuracy only", NAVY]].forEach((st, i) => {
  const x = 0.5 + i * 3.1;
  s.addShape(pres.ShapeType.roundRect, { x, y: 1.75, w: 2.9, h: 1.9, rectRadius: 0.1, fill: { color: WHITE }, line: { color: "D5DEE8", width: 1 }, shadow: { type: "outer", color: "000000", opacity: 0.12, blur: 6, offset: 2, angle: 90 } });
  label(s, st[0], x, 1.9, 2.9, 0.9, { size: 44, bold: true, face: HEAD, color: st[2], align: "center" });
  label(s, st[1], x, 2.85, 2.9, 0.7, { size: 14, color: MUTED, align: "center" });
});
bullets(s, ["Cleaned: no empty or identical answers, chosen must score 1+ point higher", "Test prompts never appear in training", "Base model: DistilBERT with a 1-number reward head"], 0.5, 3.95, 9, 1.4, 15);
s.addNotes("This is the input. All three models see the same data. Test prompts are kept out of training so accuracy is honest.");

// ---------- 5. Reward model ----------
s = pres.addSlide(); bg(s, WHITE); title(s, "The reward model: scores an answer");
box(s, 0.5, 1.4, 2.3, 0.8, "Prompt + answer A\n(chosen)", { fill: PALE_T, line: TEAL, size: 14 });
box(s, 0.5, 2.6, 2.3, 0.8, "Prompt + answer B\n(rejected)", { fill: PALE_R, line: RED, size: 14 });
arrow(s, 2.8, 1.8, 3.6, 2.5); arrow(s, 2.8, 3.0, 3.6, 2.7);
box(s, 3.6, 1.95, 2.0, 1.1, "DistilBERT\n+ reward head", { fill: PALE_N, line: NAVY, size: 15, bold: true });
arrow(s, 5.6, 2.3, 6.3, 1.8); arrow(s, 5.6, 2.7, 6.3, 3.0);
box(s, 6.3, 1.4, 1.3, 0.8, "score\nr(A)", { fill: PALE_T, size: 14 });
box(s, 6.3, 2.6, 1.3, 0.8, "score\nr(B)", { fill: PALE_R, size: 14 });
arrow(s, 7.6, 1.8, 8.2, 2.3); arrow(s, 7.6, 3.0, 8.2, 2.7);
box(s, 8.2, 1.95, 1.4, 1.1, "loss", { fill: PALE_A, line: AMBER, size: 16, bold: true });
s.addText([{ text: "Loss = −log σ( r(A) − r(B) )", options: { bold: true } }, { text: "   small when the chosen answer scores higher" }],
  { x: 0.5, y: 3.8, w: 9, h: 0.5, fontFace: BODY, fontSize: 17, color: NAVY, margin: 0, isTextBox: true });
label(s, "Only the last 2 transformer blocks and the head are trained (14.8M of 67M parameters), the same for all three models.", 0.5, 4.4, 9, 0.7, { size: 14, color: MUTED });
s.addNotes("The model reads a question and an answer and outputs one number. Training pushes the chosen answer's number above the rejected one's (Bradley-Terry loss).");

// ---------- 6. Federated learning ----------
s = pres.addSlide(); bg(s, LIGHT); title(s, "Federated learning: data stays home");
[0, 1, 2, 3, 4].forEach(i => {
  const y = 1.25 + i * 0.78;
  box(s, 0.5, y, 1.7, 0.6, `Client ${i + 1}\nown data`, { fill: PALE_A, size: 12 });
  arrow(s, 2.2, y + 0.3, 3.9, 2.95, MUTED);
});
box(s, 3.9, 2.2, 1.9, 1.5, "Server\naverages the\nupdates", { fill: PALE_T, line: TEAL, lw: 2, size: 15, bold: true });
arrow(s, 5.8, 2.95, 6.4, 2.95, TEAL);
box(s, 6.4, 2.45, 1.4, 1.0, "Better\nglobal model", { fill: PALE_T, size: 13 });
bullets(s, ["Only weights travel", "Raw feedback never leaves a client", "~59 MB per client per round"], 6.2, 3.7, 3.4, 1.5, 14);
label(s, "Details of the averaging: last slide", 6.2, 1.5, 3.4, 0.6, { size: 13, italic: true, color: MUTED });
s.addNotes("Each client keeps its own 1,000 pairs. The server only ever sees model weights. How the averaging works is explained on the FedAvg slide at the end.");

// ---------- 7. Differential privacy ----------
s = pres.addSlide(); bg(s, WHITE); title(s, "Differential privacy: DP-SGD in each client");
const dp = ["Pick a random\nbatch of pairs", "Gradient of each\npair on its own", "Clip each to\nnorm 1.0", "Add Gaussian\nnoise", "Average and\nupdate model"];
dp.forEach((t, i) => {
  const x = 0.4 + i * 1.88;
  box(s, x, 1.5, 1.6, 1.1, t, { fill: i === 2 || i === 3 ? PALE_A : PALE_N, line: i === 2 || i === 3 ? AMBER : NAVY, size: 13 });
  label(s, String(i + 1), x + 0.65, 1.1, 0.3, 0.35, { size: 16, bold: true, color: TEAL, align: "center" });
  if (i < 4) arrow(s, x + 1.6, 2.05, x + 1.88, 2.05, MUTED);
});
bullets(s, ["Clipping: no single pair can move the model by more than a fixed amount", "Noise: hides whether any one pair was there at all", "Opacus accountant turns the noise into a number ε (smaller = more private)"], 0.5, 3.0, 9, 1.6, 16);
label(s, "Done inside every client, so the server only sees clipped and noised updates.", 0.5, 4.75, 9, 0.4, { size: 14, italic: true, color: MUTED });
s.addNotes("Why inside the client: with only 5 clients, noising whole client updates at the server would bury the learning. DP-SGD protects each individual preference instead.");

// ---------- 8. Privacy knob ----------
s = pres.addSlide(); bg(s, LIGHT); title(s, "Privacy is a dial, and we measure it");
const hdr = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY }, align: "center", fontSize: 15 } });
const cell = (t, f) => ({ text: t, options: { align: "center", fontSize: 15, fill: { color: f || WHITE }, color: INK } });
s.addTable([[hdr("Noise level σ"), hdr("Privacy budget ε"), hdr("Test accuracy"), hdr("Meaning")],
  [cell("0.6"), cell("7.86"), cell("51.8 %", PALE_R), cell("Least noise, weakest privacy (selected)", PALE_R)],
  [cell("1.0"), cell("2.15"), cell("50.8 %", PALE_A), cell("Middle", PALE_A)],
  [cell("1.5"), cell("0.94"), cell("50.0 %", PALE_T), cell("Most noise, strongest privacy", PALE_T)]],
  { x: 0.5, y: 1.3, w: 9, colW: [1.7, 2.1, 1.9, 3.3], rowH: 0.55, border: { type: "solid", color: "D5DEE8", pt: 1 }, fontFace: BODY });
bullets(s, ["Lower ε = stronger privacy and lower accuracy: the more noise, the closer to a coin flip (50 %)", "Level chosen with ε ≤ 8 on the validation set, not the test set", "For reference: federated without DP scored 64.1 %.  δ = 10⁻⁴"], 0.5, 3.8, 9, 1.4, 16);
s.addNotes("Epsilon values are computed with the Opacus RDP accountant for 1,000 pairs per client, 3 rounds. Test accuracy is measured on 1,000 held-out pairs with a margin of about 3 points. Even the weakest privacy setting we tried, epsilon 7.86, only reaches 51.8 percent, and the two stronger settings are at chance.");

// ---------- 9. Demo ----------
s = pres.addSlide(); bg(s, WHITE); title(s, "Demo app: who picks which answer?");
box(s, 0.4, 1.7, 1.7, 1.0, "You type a\nquestion", { fill: PALE_A, line: AMBER, size: 14 });
arrow(s, 2.1, 2.2, 2.6, 2.2);
box(s, 2.6, 1.7, 2.0, 1.0, "Qwen2.5-0.5B\nwrites 4 answers", { fill: PALE_N, line: NAVY, size: 14 });
arrow(s, 4.6, 2.2, 5.1, 2.2);
["Centralized", "Federated", "Federated + DP"].forEach((n, i) => box(s, 5.1, 1.2 + i * 0.95, 2.2, 0.75, n, { fill: PALE_T, line: TEAL, size: 14, bold: true }));
arrow(s, 7.3, 2.2, 7.8, 2.2);
box(s, 7.8, 1.7, 1.8, 1.0, "Each model's\nscores + pick", { fill: PALE_A, line: AMBER, size: 14 });
bullets(s, ["Ask tab: answers, scores and the pick of each reward model", "Results tab: accuracy table and plots from results.json", "Run: python app/app.py, open 127.0.0.1:7860"], 0.5, 4.0, 9, 1.4, 15);
s.addNotes("The reward models rank answers; they do not change the chatbot. We did not run DPO, a deliberate scope cut.");

// ---------- 10. Results ----------
s = pres.addSlide(); bg(s, LIGHT); title(s, "What we got");
label(s, "Outputs", 0.5, 1.1, 4.3, 0.4, { size: 20, bold: true, face: HEAD, color: NAVY });
bullets(s, ["3 trained reward models", "results.json with accuracy and 95% margin", "Training curves + privacy-vs-accuracy plot", "Demo app and 31 passing unit tests"], 0.5, 1.6, 4.3, 3.2, 16);
label(s, "Test accuracy (1,000 pairs)", 5.2, 1.1, 4.3, 0.4, { size: 20, bold: true, face: HEAD, color: NAVY });
const ref = (t) => ({ text: t, options: { align: "center", fontSize: 14, fill: { color: WHITE }, color: MUTED, italic: true } });
const num = (t, f) => ({ text: t, options: { align: "center", fontSize: 14, fill: { color: f }, color: INK, bold: true } });
const nm = (t, f) => ({ text: t, options: { align: "left", fontSize: 14, fill: { color: f }, color: INK } });
s.addTable([
  [hdr("Model"), hdr("Accuracy"), hdr("± 95%")],
  [ref("Untrained model"), ref("49.5 %"), ref("3.1")],
  [ref("Pick the longer answer"), ref("59.8 %"), ref("3.0")],
  [nm("Centralized", PALE_T), num("65.5 %", PALE_T), cell("2.9", PALE_T)],
  [nm("Federated", PALE_T), num("64.1 %", PALE_T), cell("3.0", PALE_T)],
  [nm("Federated + DP (ε = 7.86)", PALE_A), num("51.8 %", PALE_A), cell("3.1", PALE_A)]],
  { x: 5.2, y: 1.6, w: 4.3, colW: [2.3, 1.1, 0.9], rowH: 0.42, border: { type: "solid", color: "D5DEE8", pt: 1 }, fontFace: BODY });
label(s, "Federated is within the margin of error of centralized. With DP the model stays close to the untrained model: at this noise level privacy costs most of the accuracy.", 5.2, 4.3, 4.3, 0.95, { size: 12, italic: true, color: MUTED });
s.addNotes("Real run on a Tesla T4: 5,000 training pairs, 1,000 test pairs. Grey rows are references: the untrained model (about chance) and a rule that always picks the longer answer (59.8 percent). Centralized 65.5, federated 64.1; the 1.4 point gap is smaller than the 3 point margin of error, so we cannot say federated is worse. Federated with DP at epsilon 7.86 scored 51.8, only 2.3 points above the untrained model and inside its margin, and below the longer-answer rule. Honest reading: with this noise level the privacy-protected model learned very little.");

// ---------- 11. Conclusion ----------
s = pres.addSlide(); bg(s, NAVY); title(s, "Conclusion", true);
bullets(s, ["Federated training learned almost as well as centralized (64.1 % vs 65.5 %) without pooling any feedback", "Adding differential privacy (ε = 7.86) cut accuracy to 51.8 %, close to chance: privacy has a real cost", "We measured that cost instead of guessing it", "Next: a better privacy-accuracy balance, DPO on the chatbot, uneven clients, secure aggregation"], 0.5, 1.3, 9, 3.4, 20, WHITE);
s.addNotes("Main takeaway: removing central storage costs almost nothing here, but the privacy guarantee we added did cost most of the accuracy at the noise levels we tried. The trade-off is measurable, and improving it is the next step.");

// ---------- 12. FedAvg ----------
s = pres.addSlide(); bg(s, WHITE); title(s, "FedAvg in simple words");
label(s, "Each round: send, train locally, send back, average.", 0.5, 1.0, 9, 0.4, { size: 16, color: MUTED });
// step boxes
box(s, 0.4, 1.55, 2.0, 0.9, "1  Server sends\nthe current model", { fill: PALE_T, line: TEAL, size: 13 });
arrow(s, 2.4, 2.0, 2.8, 2.0);
box(s, 2.8, 1.55, 2.0, 0.9, "2  Each client trains\non its own data", { fill: PALE_A, line: AMBER, size: 13 });
arrow(s, 4.8, 2.0, 5.2, 2.0);
box(s, 5.2, 1.55, 2.0, 0.9, "3  Clients send back\nonly new weights", { fill: PALE_A, line: AMBER, size: 13 });
arrow(s, 7.2, 2.0, 7.6, 2.0);
box(s, 7.6, 1.55, 2.0, 0.9, "4  Server averages\n= new global model", { fill: PALE_T, line: TEAL, size: 13 });
label(s, "Repeat for 3 rounds", 0.4, 2.55, 9.2, 0.3, { size: 12, italic: true, color: MUTED, align: "center" });
// worked example
label(s, "Tiny example: one weight, 3 clients", 0.5, 3.0, 4.5, 0.35, { size: 15, bold: true, color: NAVY });
const ex = [["Client A", "100 pairs", "2.0"], ["Client B", "100 pairs", "4.0"], ["Client C", "200 pairs", "6.0"]];
ex.forEach((e, i) => {
  box(s, 0.5, 3.45 + i * 0.55, 1.5, 0.45, e[0], { fill: PALE_A, size: 12 });
  label(s, e[1], 2.1, 3.45 + i * 0.55, 1.2, 0.45, { size: 12, color: MUTED, valign: "middle" });
  label(s, "weight " + e[2], 3.3, 3.45 + i * 0.55, 1.5, 0.45, { size: 13, bold: true, valign: "middle" });
});
arrow(s, 4.8, 4.25, 5.4, 4.25, TEAL);
box(s, 5.4, 3.3, 4.2, 1.9, "", { fill: PALE_T, line: TEAL, lw: 2 });
label(s, "(100×2 + 100×4 + 200×6) ÷ 400", 5.55, 3.4, 3.9, 0.4, { size: 15, bold: true, color: NAVY, align: "center" });
label(s, "= 4.5", 5.55, 3.85, 3.9, 0.6, { size: 30, bold: true, color: TEAL, align: "center", face: HEAD });
label(s, "Bigger clients count more. In our project all 5 clients hold 1,000 pairs, so it is a plain average.", 5.55, 4.5, 3.9, 0.65, { size: 12, color: MUTED, align: "center" });
s.addNotes("FedAvg = Federated Averaging. The server never sees data, only weights. New global weight = sum over clients of (client pairs / total pairs) times client weight. Same math is applied to every trainable weight in the model.");

// ---------- 13. Thank you ----------
s = pres.addSlide(); bg(s, NAVY);
s.addText("Thank you", { x: 0.6, y: 1.0, w: 8.8, h: 1.0, fontFace: HEAD, fontSize: 48, bold: true, color: WHITE, margin: 0, isTextBox: true });
label(s, "Presented by", 0.6, 2.4, 8.8, 0.4, { size: 16, color: "9FB3C8" });
s.addText([{ text: "E. Vamshi  (Roll No: 100523729016)", options: { breakLine: true } },
  { text: "G. Roshan  (Roll No: 100523729018)", options: { breakLine: true } },
  { text: "K. Ajay  (Roll No: 100523729033)" }],
  { x: 0.6, y: 2.8, w: 8.8, h: 1.35, fontFace: BODY, fontSize: 22, bold: true, color: WHITE, margin: 0, paraSpaceAfter: 6, isTextBox: true });
label(s, "Department of CSE, University College of Engineering (A), Osmania University", 0.6, 4.85, 8.8, 0.5, { size: 14, color: "9FB3C8" });
[0, 1, 2].forEach(i => s.addShape(pres.ShapeType.ellipse, { x: 0.6 + i * 0.55, y: 4.4, w: 0.25, h: 0.25, fill: { color: [TEAL, AMBER, WHITE][i] }, line: { color: [TEAL, AMBER, WHITE][i] } }));

pres.writeFile({ fileName: "Federated_RLHF_Presentation.pptx" }).then(() => console.log("saved"));
