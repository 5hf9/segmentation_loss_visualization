// Text, equations and code for each loss.
//   formula, gradient   LaTeX (String.raw keeps the backslashes). gradient: "" hides that section.
//   plain               the formula as plain text, shown if KaTeX cannot load
//   use, limits         [text, paper, place in the paper]. Every point needs a source.
//   torch               checked against the reference values by tools/check_snippets.py
// Text between $ signs is maths.

const tex = String.raw;

export const PAPERS = {
  ronneberger: { cite: "Ronneberger et al., 2015", title: "U-Net: Convolutional Networks for Biomedical Image Segmentation", url: "https://arxiv.org/abs/1505.04597" },
  milletari: { cite: "Milletari et al., 2016", title: "V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation", url: "https://arxiv.org/abs/1606.04797" },
  rahman: { cite: "Rahman & Wang, 2016", title: "Optimizing Intersection-Over-Union in Deep Neural Networks for Image Segmentation", url: "https://home.cs.umanitoba.ca/~ywang/papers/isvc16.pdf" },
  salehi: { cite: "Salehi et al., 2017", title: "Tversky loss function for image segmentation using 3D fully convolutional deep networks", url: "https://arxiv.org/abs/1706.05721" },
  lin: { cite: "Lin et al., 2017", title: "Focal Loss for Dense Object Detection", url: "https://arxiv.org/abs/1708.02002" },
  abraham: { cite: "Abraham & Khan, 2018", title: "A Novel Focal Tversky loss function with improved Attention U-Net for lesion segmentation", url: "https://arxiv.org/abs/1810.07842" },
  kervadec: { cite: "Kervadec et al., 2019", title: "Boundary loss for highly unbalanced segmentation", url: "https://arxiv.org/abs/1812.07032" },
  bertels: { cite: "Bertels et al., 2019", title: "Optimizing the Dice Score and Jaccard Index for Medical Image Segmentation: Theory & Practice", url: "https://arxiv.org/abs/1911.01685" },
  mehrtash: { cite: "Mehrtash et al., 2019", title: "Confidence Calibration and Predictive Uncertainty Estimation for Deep Medical Image Segmentation", url: "https://arxiv.org/abs/1911.13273" },
  mukhoti: { cite: "Mukhoti et al., 2020", title: "Calibrating Deep Neural Networks using Focal Loss", url: "https://arxiv.org/abs/2002.09437" },
  jadon: { cite: "Jadon, 2020", title: "A survey of loss functions for semantic segmentation", url: "https://arxiv.org/abs/2006.14822" },
  tilborghs: { cite: "Tilborghs et al., 2022", title: "The Dice loss in the context of missing or empty labels: Introducing Φ and ϵ", url: "https://arxiv.org/abs/2207.09521" },
};

// Notation: [symbol, meaning]
const p = [tex`p_i`, tex`predicted probability, $p_i = \sigma(z_i)$`];
const t = [tex`t_i`, tex`ground truth, $t_i \in \{0, 1\}$`];
const z = [tex`z_i`, "logit, the network output"];
const N = [tex`N`, "number of pixels"];
const eps = (value) => [tex`\varepsilon`, tex`smoothing constant, $\varepsilon = ${value}$`];
const counts = [
  [tex`TP`, tex`true positives, $\sum_i p_i t_i$`],
  [tex`FP`, tex`false positives, $\sum_i p_i (1 - t_i)$`],
  [tex`FN`, tex`false negatives, $\sum_i (1 - p_i)\, t_i$`],
];

export const CONTENT = {
  bce: {
    what: "Penalizes each pixel independently by the negative log-probability of its true class.",
    formula: tex`L = \frac{1}{N}\sum_i \big[-t_i \log p_i - (1-t_i)\log(1-p_i)\big]`,
    plain: "L = mean( −t·log(p) − (1−t)·log(1−p) )",
    gradient: tex`\frac{\partial L}{\partial p_i} = \frac{1}{N}\left(-\frac{t_i}{p_i} + \frac{1-t_i}{1-p_i}\right) \qquad \frac{\partial L}{\partial z_i} = \frac{p_i - t_i}{N}`,
    symbols: [p, t, z, N],
    use: [
      ["Works best when the classes are evenly distributed.", "jadon", "Table II"],
      ["Gives better calibrated probabilities than Dice loss.", "mehrtash", "Sec. I"],
    ],
    limits: [
      ["Difficult to train under high class imbalance, such as images that are mostly background.", "mehrtash", "Sec. I"],
      ["U-Net needs a per-pixel weight map to correct for class frequency and to separate touching cells.", "ronneberger", "Sec. 3"],
    ],
    torch: `import torch.nn.functional as F

def bce_loss(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target)`,
  },
  dice: {
    what: "Measures the overlap between prediction and ground truth over the whole image.",
    formula: tex`L = 1 - \frac{2\sum_i p_i t_i + \varepsilon}{\sum_i p_i + \sum_i t_i + \varepsilon}`,
    plain: "L = 1 − (2·Σpt + ε) / (Σp + Σt + ε)",
    gradient: tex`\frac{\partial L}{\partial p_i} = -\frac{2 t_i B - A}{B^2} \qquad \begin{aligned} A &= 2\textstyle\sum_j p_j t_j + \varepsilon \\ B &= \textstyle\sum_j p_j + \sum_j t_j + \varepsilon \end{aligned}`,
    symbols: [p, t, z, eps(1)],
    use: [
      ["Handles strong imbalance between foreground and background without class weights.", "milletari", "Sec. 3"],
      ["Overlap losses such as Dice score higher than cross entropy when the metric is Dice or IoU.", "bertels", "Sec. 4"],
    ],
    limits: [
      ["Better segmentation than cross entropy, but poorly calibrated probabilities.", "mehrtash", "Sec. III"],
      [tex`With an empty ground truth, learning depends on $\varepsilon$ and on summing per image or per batch.`, "tilborghs", "Sec. 2"],
      [tex`The original formula squares $p_i$ and $t_i$ in the denominator. This page uses the version without squares.`, "milletari", "Sec. 3"],
    ],
    torch: `import torch

def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    tp = (p * target).sum()
    return 1 - (2 * tp + eps) / (p.sum() + target.sum() + eps)`,
  },
  tversky: {
    what: tex`Generalizes Dice with separate weights for false positives ($\alpha$) and false negatives ($\beta$).`,
    formula: tex`L = 1 - \frac{TP + \varepsilon}{TP + \alpha\,FP + \beta\,FN + \varepsilon}`,
    plain: "L = 1 − (TP + ε) / (TP + α·FP + β·FN + ε)",
    gradient: "",
    symbols: [...counts, [tex`\alpha, \beta`, "weights of false positives and false negatives"], eps(0.5), p, t],
    use: [
      [tex`Small lesions, where missing one matters most. $\beta > \alpha$ raises recall.`, "salehi", "Sec. 2.2"],
      [tex`$\alpha = 0.3$, $\beta = 0.7$ gave the best lesion segmentation in the original study.`, "salehi", "Sec. 3"],
    ],
    limits: [
      [tex`Higher recall costs precision. The Dice score fell at $\beta \ge 0.8$.`, "salehi", "Table 1"],
      [tex`Some papers swap the roles of $\alpha$ and $\beta$.`, "abraham", "Sec. 2.1"],
    ],
    torch: `import torch

def tversky_loss(logits, target, alpha=0.3, beta=0.7, eps=0.5):
    p = torch.sigmoid(logits)
    tp = (p * target).sum()
    fp = (p * (1 - target)).sum()
    fn = ((1 - p) * target).sum()
    return 1 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)`,
  },
  f1: {
    what: "Harmonic mean of precision and recall. For binary masks it is identical to Dice.",
    formula: tex`L = 1 - \frac{TP + \varepsilon}{TP + \tfrac12 FP + \tfrac12 FN + \varepsilon}`,
    plain: "L = 1 − (TP + ε) / (TP + ½·FP + ½·FN + ε)",
    gradient: "",
    symbols: [...counts, eps(0.5), p, t],
    use: [
      [tex`Same cases as Dice. Tversky with $\alpha = \beta = 0.5$ equals both Dice and the F1 score.`, "salehi", "Sec. 2.2"],
    ],
    limits: [
      ["Weights false positives and false negatives equally, which can give high precision but low recall.", "abraham", "Sec. 2.1"],
    ],
    torch: `import torch

def f1_loss(logits, target, eps=0.5):
    p = torch.sigmoid(logits)
    tp = (p * target).sum()
    fp = (p * (1 - target)).sum()
    fn = ((1 - p) * target).sum()
    return 1 - (tp + eps) / (tp + 0.5 * fp + 0.5 * fn + eps)`,
  },
  iou: {
    what: "Intersection over union, also known as Jaccard loss.",
    formula: tex`L = 1 - \frac{\sum_i p_i t_i + \varepsilon}{\sum_i p_i + \sum_i t_i - \sum_i p_i t_i + \varepsilon}`,
    plain: "L = 1 − (Σpt + ε) / (Σp + Σt − Σpt + ε)",
    gradient: "",
    symbols: [p, t, z, eps(1)],
    use: [
      ["Optimizes the IoU metric directly, with the largest gains over softmax loss on small objects.", "rahman", "Sec. 4"],
      ["Overlap losses such as IoU score higher than cross entropy when the metric is Dice or IoU.", "bertels", "Sec. 4"],
    ],
    limits: [
      ["Approximates IoU, because it uses probabilities instead of pixel counts.", "rahman", "Sec. 3.2"],
      ["No significant difference from Dice loss in practice.", "bertels", "Sec. 4"],
    ],
    torch: `import torch

def iou_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    tp = (p * target).sum()
    return 1 - (tp + eps) / (p.sum() + target.sum() - tp + eps)`,
  },
  focal: {
    what: "Cross entropy with a factor that reduces the contribution of well-classified pixels.",
    formula: tex`L = \frac{1}{N}\sum_i \big[-\alpha\, t_i (1-p_i)^{\gamma} \log p_i - (1-\alpha)(1-t_i)\, p_i^{\gamma} \log(1-p_i)\big]`,
    plain: "L = mean( −α·t·(1−p)^γ·log(p) − (1−α)·(1−t)·p^γ·log(1−p) )",
    gradient: "",
    symbols: [p, t, z, N, [tex`\alpha`, "weight of the object class"], [tex`\gamma`, tex`focusing parameter, $\gamma = 0$ gives weighted cross entropy`]],
    use: [
      ["Extreme foreground-background imbalance, such as 1:1000. Proposed for object detection.", "lin", "Sec. 3"],
      ["Better calibrated than cross entropy in classification networks.", "mukhoti", "Sec. 1"],
    ],
    limits: [
      [tex`$\alpha$ and $\gamma$ interact and must be chosen together. $\gamma = 2$, $\alpha = 0.25$ worked best.`, "lin", "Sec. 4.1"],
      [tex`A very high $\gamma$ makes gradients vanish early, and training can fail.`, "mukhoti", "Sec. 4"],
    ],
    torch: `import torch.nn.functional as F

def focal_loss(logits, target, alpha=0.25, gamma=2.0):
    log_p, log_q = F.logsigmoid(logits), F.logsigmoid(-logits)
    p, q = log_p.exp(), log_q.exp()
    loss = -alpha * target * q**gamma * log_p
    loss = loss - (1 - alpha) * (1 - target) * p**gamma * log_q
    return loss.mean()`,
  },
  boundary: {
    what: "Weights each pixel by its signed distance to the ground truth outline.",
    formula: tex`L = \frac{1}{N}\sum_i \phi_i\, p_i`,
    plain: "L = mean( φ·p )",
    gradient: "",
    symbols: [[tex`\phi_i`, "signed distance to the ground truth outline, negative inside the object"], p, z, N],
    use: [
      ["Highly unbalanced segmentation. In one dataset the foreground can be 500 times smaller than the background.", "kervadec", "Sec. 1"],
      ["Combined with a regional loss such as Dice, with a boundary weight that starts at 0.01 and grows every epoch.", "kervadec", "Sec. 3.5"],
    ],
    limits: [
      ["Used alone, the network quickly collapses to an empty foreground.", "kervadec", "Sec. 3.6.1"],
    ],
    torch: `import numpy as np
import torch
from scipy.ndimage import distance_transform_edt as edt

def signed_distance(target):
    t = target.bool().cpu().numpy()
    if t.all() or not t.any():
        return torch.zeros_like(target)
    phi = np.where(t, 1 - edt(t), edt(~t))
    return torch.as_tensor(phi, dtype=target.dtype, device=target.device)

def boundary_loss(logits, target):
    return (signed_distance(target) * torch.sigmoid(logits)).mean()`,
  },
};
