# Segmentation loss visualization

A static site for GitHub Pages: plain ES modules, no build step, no runtime packages.

## Who writes what

**The repo owner writes `src/losses/*.js` to learn. Do not fill in a loss, or show its derived gradient, unless they ask for the answer in plain words.** `bce.js` is the finished example.

When they ask for help with a loss:
1. Run its tests and read the message.
2. Give one hint at a time, smallest first: a question, then the rule to use, then one step of the algebra.
3. Do not put solutions or gradient formulas in stubs, tests, comments or `src/content.js`.

Claude maintains everything else. The owner may reword `src/content.js`; keep their wording.

## Rules

- A loss is `(p, t, { params, phi }) => ({ value, grad })`, where `grad` is dL/dp as a Float64Array. `src/soften.js` turns it into the logit gradient.
- The formula of a loss appears in its stub, `src/content.js` (equation and PyTorch snippet) and `tools/make_fixtures.py`. Change them together, then run `python3 tools/make_fixtures.py` and `python3 tools/check_snippets.py`.
- Every "When to use" and "Limitations" point cites a paper and a place in it. Read the paper before adding or changing one. Paraphrase; do not guess.
- To add a loss, follow the comment at the top of `src/registry.js`. Give it a `group`; the menu builds itself.
- Object classes are listed in `CLASSES` in `src/cat.js`. A loss gets the selected class against the rest. A loss that sums over classes (such as generalized Dice) needs a wider contract first.
- Use relative URLs only. The site is served from `/segmentation_loss_visualization/`, not from `/`.
- An unfinished loss throws `NotBuilt`. It must never break the page or fail the tests.
- Files in `test/` are all run by `node --test`, so do not put helper scripts there.

## Site style

- Minimal and professional: dark by default with a light option, neutral colours, Source Sans 3, small controls, nothing decorative.
- Text is short and factual, with standard terms (false negative, logit, ground truth). No taglines, no conversational or instructional prose. If a label is enough, do not add a sentence.
- Drawing must stay smooth. Input handlers only call `update()` in `src/app.js`; the work happens once per frame, picture first.

## Commands

- `npm test`
- `npm start`, then open http://localhost:8000/segmentation_loss_visualization/
