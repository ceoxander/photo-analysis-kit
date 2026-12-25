# photo-analysis-kit

Classic image maths for paid photo-analysis jobs. No generative AI.

Produces a deliverable package from one clean input image:

- 31+ processed variants (autocontrast, gamma, sharpen, motion deconvolution, channels, etc.)
- 2 comparison sheets
- silhouette outline (brightness-based, suggested)
- annotated guide (arm axis, zones, labels)
- measurements JSON (region means, arm axis angle, silhouette area)
- optional annotated client copy if a marked copy is supplied

## Usage

```bash
python3 analyze.py input.jpg --out ./package
python3 analyze.py input.jpg --marked client_marked.jpg --out ./package
```

Requires Python 3.10+, Pillow, numpy.

## Install

```bash
pip install -r requirements.txt
```

## Notes

- No AI generation. All transforms are deterministic (Pillow + numpy).
- Silhouette is a suggested outline from brightness; not an exact body boundary.
- Built for Xander Digital paid photo-analysis jobs (LuxTheWay-style).
