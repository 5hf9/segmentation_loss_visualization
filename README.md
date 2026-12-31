# Segmentation loss playground

Paint a mistake on a cat and see which pixels each segmentation loss pushes, and how hard.

Everything runs in the browser. There is no server and no build step.

## Run it

```bash
npm start
```

Then open http://localhost:8000/segmentation_loss_visualization/. That is the same path GitHub Pages uses. Opening `index.html` directly does not work: browsers block JavaScript modules on `file://`.

## Losses

| Loss | File | Status |
|---|---|---|
| Cross entropy | `src/losses/bce.js` | done |
| Dice | `src/losses/dice.js` | done |
| Tversky | `src/losses/tversky.js` | to do |
| F1 | `src/losses/f1.js` | to do |
| IoU | `src/losses/iou.js` | to do |
| Focal | `src/losses/focal.js` | to do |
| Boundary | `src/losses/boundary.js` | to do |

## Write a loss

1. Read `src/losses/bce.js`. It is the finished example.
2. Open the loss's file. The comment has the formula and what to work out on paper.
3. Replace the `throw` line with your code. Return `{ value, grad }`, where `grad[i]` is dL/dp[i].
4. Run its tests, and leave them running while you work:

   ```bash
   node --test --watch --test-name-pattern=tversky
   ```

5. Reload the page. The button switches on by itself.
6. Add your gradient equation to `src/content.js`, and the page shows it under the formula.

The value and the gradient have separate tests, so you can finish the value first. The gradient is checked against a numerical estimate and against PyTorch.

## How it works

1. The painted prediction becomes logits: `z = confidence × distance to the outline`, then `p = sigmoid(z)`.
2. The loss returns its value and dL/dp.
3. The chain rule gives the gradient on the logit: `dL/dz = dL/dp · p(1 − p)`. This is what a network receives.
4. The heatmap colours it. Teal means training raises p there; orange means it lowers p.

`test/fixtures.json` holds the PyTorch reference values. Rebuild it with `python3 tools/make_fixtures.py` (needs PyTorch and NumPy).
