# Python & Conda Environments (`envs/`)

Spec2Track separates **lightweight runtime deployment** (running frozen scripts on any lab CPU) from **development & manuscript analysis**.

## 1. Minimal CPU Runtime (`requirements.txt` / `requirements-tracker-minimal.txt`)

All frozen tracking and analysis scripts (`track_*.py`, `analyze_*.py`, `concat_openfield_chunks.py`) depend on just six scientific Python packages (with zero LLM or GPU dependencies):

- `opencv-python`
- `numpy`
- `scipy`
- `pandas`
- `matplotlib`
- `pillow`

Install into any Python 3.10–3.12+ virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r envs/requirements-tracker-minimal.txt
```

*(Note: `tkinter` ships with most standard Python installers on macOS/Windows and via `python3-tk` on Linux; headless `--no-gui` CLI runs never import `tkinter`.)*

## 2. Full Core Conda Environment (`environment-core.yml`)

For running the trackers, `tkinter` GUIs, `ffmpeg`-backed video conversion, DeepLabCut/Parquet readers, and statistical manuscript analysis notebooks:

```bash
conda env create -f envs/environment-core.yml
conda activate behavior_tracking
```

### API Keys (Only If Re-Running MLLM Synthesis / Ablation Trials)
Frozen tracking scripts never make network or API calls. If you run separate MLLM prompt-comparison experiments, set provider keys in your shell environment rather than hardcoding them in scripts:

```bash
export GEMINI_API_KEY="..."
export OPENAI_API_KEY="..."
export ANTHROPIC_API_KEY="..."
```
