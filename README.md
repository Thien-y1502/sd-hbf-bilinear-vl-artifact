# Exchange Structure in Bilinear Vision-Language Fusion

**Public Reproducibility Code, Benchmark Data, and Publication Figure Artifact (`v1.0.0`)**

Reproducibility code, frozen Stage 1/2/3 CLASH, SugarCrepe, ARO, and Winoground benchmarks, and V2 LaTeX-matched vector figures for Exchange Structure in Bilinear Vision-Language Fusion.

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

Run the standalone CPU `scikit-learn` implementation of the Hirota $\mathbb{Z}_2$ even/odd symmetric-skew bilinear projection (`TruncatedSVD` + $H^+/H^-$ operator + `LogisticRegression` / `MLPClassifier`) directly on the archived frozen CLIP ViT-B/32 and SigLIP-B/16 embeddings (`experiments/cache/winoground_embs.npz`), verify exact $\mathbb{Z}_2$ parity and archived CLASH/SugarCrepe/ARO/Winoground CSV results, and render summary figures into `outputs_cpu/`:

```bash
pip install -r requirements_cpu.txt
python run_sklearn_repro.py
```

The original PyTorch GPU fine-tuning scripts (`experiments/extract_stage3_embeddings.py`, `experiments/models_sdhbf.py`, `experiments/run_stage3_experiments.py`) and archived result tables remain preserved intact for full multi-seed provenance.

## Repository Structure

- `experiments/` — Executable simulation, statistical analysis, and verification scripts along with exact CSV/JSON result tables.
- `reproducibility/` — Archived baseline verification scripts and preserved benchmark data records (when applicable).
- `figures_studio/` — Standalone LaTeX/TikZ (`.tikz.tex`) and Python/Matplotlib (`script.py`, `q1_figure_kit.py`) figure generators with traceable `plot_data.csv`, `provenance.json`, PDF, SVG, and 600 DPI PNG outputs.
- `requirements.txt` — Python dependencies required to execute reproducibility and plotting scripts.
- `SHA256SUMS.txt` — Cryptographic integrity manifest for all archived files.
- `CITATION.cff` & `.zenodo.json` — Structured citation and Zenodo archival metadata.

## License & Scope

Released under the [MIT License](LICENSE). This repository contains strictly the standalone academic code, benchmark data, and figure-generation pipelines required to reproduce the published manuscript results.
