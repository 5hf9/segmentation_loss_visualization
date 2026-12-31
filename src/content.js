// The words and equations for each loss. Edit freely: nothing else depends on the wording.
//   formula, gradient   LaTeX (String.raw keeps the backslashes)
//   plain               the same formula as plain text, shown if KaTeX cannot load
//   gradient            leave it as "" until you have derived it, then the page shows it too
export const CONTENT = {
  bce: {
    what: "Scores every pixel on its own: how surprised is the model by the right answer? A confident mistake costs far more than a hesitant one.",
    formula: String.raw`L = \frac{1}{N}\sum_i \big[-t_i \log p_i - (1-t_i)\log(1-p_i)\big]`,
    plain: "L = mean( −t·log(p) − (1−t)·log(1−p) )",
    gradient: String.raw`\frac{\partial L}{\partial p_i} = \frac{1}{N}\left(-\frac{t_i}{p_i} + \frac{1-t_i}{1-p_i}\right) \qquad \frac{\partial L}{\partial z_i} = \frac{p_i - t_i}{N}`,
    use: ["As a first choice when object and background are roughly balanced.", "When you need probabilities that mean something, not only a mask."],
    watch: ["Every pixel counts the same, so a large background can drown out a small object.", "It does not know about shape. Ten scattered wrong pixels cost the same as ten in one hole."],
    look: "On the logit, the gradient is simply p − t. Confidently wrong pixels get the strongest push, so a missing part lights up fully.",
  },
  dice: {
    what: "Scores the overlap between prediction and truth over the whole image, instead of pixel by pixel.",
    formula: String.raw`L = 1 - \frac{2\sum_i p_i t_i + \varepsilon}{\sum_i p_i + \sum_i t_i + \varepsilon}`,
    plain: "L = 1 − (2·Σpt + ε) / (Σp + Σt + ε)",
    gradient: String.raw`\frac{\partial L}{\partial p_i} = -\frac{2 t_i B - A}{B^2} \qquad \begin{aligned} A &= 2\textstyle\sum_j p_j t_j + \varepsilon \\ B &= \textstyle\sum_j p_j + \sum_j t_j + \varepsilon \end{aligned}`,
    use: ["When the object is small compared with the background.", "When you will report the Dice score anyway."],
    watch: ["With an empty truth, ε decides the loss. Think about how your data handles empty images.", "Training can be less steady than with cross entropy, which is why the two are often added together.", "Some libraries square p and t in the denominator. This page does not."],
    look: "Compare the two gradient views on a missing part. The logit view goes quiet where the model is confidently wrong.",
  },
  tversky: {
    what: "Dice with two prices: α for painting too much, β for missing something.",
    formula: String.raw`L = 1 - \frac{TP + \varepsilon}{TP + \alpha\,FP + \beta\,FN + \varepsilon}`,
    plain: "L = 1 − (TP + ε) / (TP + α·FP + β·FN + ε)",
    gradient: "",
    use: ["When a miss is worse than a false alarm, as in lesion detection: set β above α.", "When a false alarm is worse: set α above β."],
    watch: ["Papers and libraries do not all agree on which of α and β goes with misses. Check before you copy settings.", "It inherits Dice's trouble with empty truths."],
    look: "Move α and β, and watch the balance shift between missed and extra pixels.",
  },
  f1: {
    what: "F1 balances precision and recall. For a binary mask it is the same quantity as Dice, so this heatmap matches the Dice one.",
    formula: String.raw`L = 1 - F_1 = 1 - \frac{TP + \varepsilon}{TP + \tfrac12 FP + \tfrac12 FN + \varepsilon}`,
    plain: "L = 1 − (TP + ε) / (TP + ½·FP + ½·FN + ε)",
    gradient: "",
    use: ["Whenever you would use Dice. Pick the name your readers know."],
    watch: ["This is not Boundary F1, which compares outlines only.", "The F1 score itself uses hard 0 and 1 predictions and has no useful gradient. This is its soft version."],
    look: "Switch between F1 and Dice. Nothing should change.",
  },
  iou: {
    what: "Overlap divided by union, also called Jaccard loss. It ranks masks in the same order as Dice, but charges more for a partial overlap.",
    formula: String.raw`L = 1 - \frac{\sum_i p_i t_i + \varepsilon}{\sum_i p_i + \sum_i t_i - \sum_i p_i t_i + \varepsilon}`,
    plain: "L = 1 − (Σpt + ε) / (Σp + Σt − Σpt + ε)",
    gradient: "",
    use: ["When your benchmark reports IoU."],
    watch: ["It behaves much like Dice, so adding both rarely brings anything new.", "It also depends on ε when the truth is empty."],
    look: "The pattern is close to Dice. Compare the numbers on the colour scale, not only the colours.",
  },
  focal: {
    what: "Cross entropy that turns itself down on pixels the model already gets right, so the hard ones decide the training.",
    formula: String.raw`L = \frac{1}{N}\sum_i \big[-\alpha\, t_i (1-p_i)^{\gamma} \log p_i - (1-\alpha)(1-t_i)\, p_i^{\gamma} \log(1-p_i)\big]`,
    plain: "L = mean( −α·t·(1−p)^γ·log(p) − (1−α)·(1−t)·p^γ·log(1−p) )",
    gradient: "",
    use: ["When easy background pixels vastly outnumber the interesting ones."],
    watch: ["Wrong labels look like hard pixels, so it chases them.", "Its values are much smaller than cross entropy's. Give it a larger weight when you mix them.", "Its probabilities are usually less well calibrated than those from plain cross entropy."],
    look: "Raise γ, and the uncertain rim around the outline fades while real mistakes stay.",
  },
  boundary: {
    what: "Weights each pixel by its distance to the true outline, so far-away mistakes cost more than near ones (Kervadec et al., 2019).",
    formula: String.raw`L = \frac{1}{N}\sum_i \phi_i\, p_i`,
    plain: "L = mean( φ·p ), where φ is the signed distance to the true outline",
    gradient: "",
    use: ["Together with Dice or cross entropy, when the outline matters or the object is very small."],
    watch: ["Rarely used alone. A common recipe starts with a region loss and slowly raises the boundary weight.", "The value can be below zero, because φ is negative inside the object.", "It is not the Boundary F1 score."],
    look: "Look at dL/dp first and repaint the prediction. Then switch to the logit view and do it again.",
  },
};
