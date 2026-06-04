# DoGPT

DoGPT is a lightweight Small Language Model (SLM) research and tooling repository that trains conversational models from personal chat exports and synthetic augmentation. It contains a full pipeline for preprocessing, training, evaluation, and comparison to a baseline LoRA-tuned model.

**Goals:**

- Provide a reproducible, small-scale pipeline for personal/chat-style SLMs.
- Offer a baseline comparison using LoRA fine-tuning on an off-the-shelf model.
- Make experiments easy to reproduce locally on GPU or CPU.

**Quick links:**

- Training pipeline: `01_standalone_slm/`
- Baseline comparison: `02_baseline_slm/`
- Data: `data/` (preprocessed corpus at `data/data.txt`)
- Checkpoints: `01_standalone_slm/artifacts/`

## Project layout

```text
DoGPT/
├── 01_standalone_slm/       # End-to-end custom SLM pipeline (preprocess/train/test/chat/visualize)
├── 02_baseline_slm/         # Baseline model fine-tuning + evaluation (LoRA)
└── data/                    # Raw and synthetic datasets (raw_data/, synth_data/, data.txt)
```

## Requirements

- Python 3.10+ (3.12 recommended)
- CUDA toolkit (optional, for GPU training)
- `conda` or `virtualenv` for isolated environments

Minimal Python packages used (examples): `torch`, `transformers`, `datasets`, `accelerate`, `peft`.

## Quick start

1. Create and activate environment (Conda example):

```bash
conda create -n dogpt python=3.12 -y
conda activate dogpt
```

2. Install core dependencies:

```bash
pip install -U pip
pip install torch transformers datasets accelerate peft safetensors
```

3. Prepare data and run preprocessing:

```bash
python 01_standalone_slm/01_preprocessing.py --input_dir data/raw_data --output data/data.txt
```

4. Train (example):

```bash
python 01_standalone_slm/02_training.py --data_path data/data.txt --output_dir 01_standalone_slm/artifacts/checkpoints/epoch_1
```

5. Evaluate and chat with the model:

```bash
python 01_standalone_slm/03_test.py --checkpoint 01_standalone_slm/artifacts/checkpoints/best
python 01_standalone_slm/04_chat.py --checkpoint 01_standalone_slm/artifacts/dogpt
```

Notes: the scripts accept additional args; run `--help` on each script for available flags.

## Data and privacy

- Raw chat exports live in `data/raw_data/`. These files often contain personal or sensitive information — do not commit them to a public repo.
- A combined, preprocessed training corpus is stored at `data/data.txt` and is the default input for training.
- Synthetic augmentation is under `data/synth_data/`.

## Artifacts and checkpoints

- Checkpoints are saved under `01_standalone_slm/artifacts/checkpoints/` per-epoch and the best run is stored at `01_standalone_slm/artifacts/checkpoints/best/`.
- A finalized model build can be found at `01_standalone_slm/artifacts/dogpt/`.

## Baseline comparison

The `02_baseline_slm/` folder contains code and example checkpoints for fine-tuning a larger model (e.g., Qwen3.5-0.8B) using LoRA adapters. Use it to reproduce baseline fine-tuning and compare metrics.

## Troubleshooting & tips

- GPU memory: reduce batch size or sequence length if you run out of memory.
- Deterministic runs: set seeds in training scripts where available.
- Accelerate: consider `accelerate` for multi-GPU setups; see `transformers` docs.

## Contributing

- Open issues for bugs or feature requests.
- For code changes, create a branch, add tests if applicable, and open a PR with a clear description of changes.

## License & credits

- This repository contains research code and scripts — add a license file if you plan to publish (e.g., MIT, Apache-2.0).
- Models and synthetic data generators used in experiments are credited to their respective authors (OpenAI, Anthropic, Google, etc.) and their usage must follow each provider's terms.

---

If you'd like, I can also:

- add a `requirements.txt` or `environment.yml` for reproducible installs,
- expand per-script `--help` examples into the README,
- or create a short CONTRIBUTING.md and LICENSE file.
