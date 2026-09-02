# Organ-Agents inference demo

The demo performs serial autoregressive inference with the nine packaged Simulator adapters and role adapters.

## Environment

The verified environment is Ubuntu 22.04, Python 3.12.3, CUDA 12.4, PyTorch 2.5.1+cu124, Transformers 4.57.6, PEFT 0.20.0, Accelerate 1.14.0, and Safetensors 0.8.0. Inference uses FP16 on an NVIDIA GPU with at least 20 GB memory.

```bash
conda env create -f demo/environment.yml
conda activate organ-agents-demo
```

For a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r demo/requirements.txt
```

## Input files

The demo requires three input files:

- `patient_windows.jsonl`: one JSON object per line with a `prompt` string. Each prompt contains `<baseinfo_id>`, `<system>`, `<ICU Time>`, variable-history arrays, and `<treatment_id>` tags.
- `baseinfo.json`: a JSON object mapping patient identifiers to demographic text.
- `treatment.json`: a JSON object mapping patient identifiers to treatment event arrays in `[ICU hour, value]` form.

No response or ground-truth field is required for inference. When the records file contains more than one patient, pass `--patient-id`.

`demo/data` contains one de-identified patient instance with 189 time-window records, base information, and treatment events.

## Adapters

`models/` contains two distinct adapter types:

- Nine Stage-I Simulator adapters, one per organ system. Their directory names identify the target system, so they contain `adapter_config.json` and adapter weights but no `adapter_role.json`.
- Three role adapters: Analyzer, Correlator, and Compensator. Each contains `adapter_config.json`, adapter weights, and `adapter_role.json` with the matching role.

## Complete inference

```bash
python -m demo.run_demo \
  --records-path demo/data/patient_windows.jsonl \
  --baseinfo-path demo/data/baseinfo.json \
  --treatment-path demo/data/treatment.json \
  --models-dir demo/models \
  --output outputs/inference.json
```

The default applies Compensator residuals to predictions with confidence below 0.7. `--no-apply-compensation` records residuals without changing the rolled-forward state.

## Simulator-only inference

```bash
python -m demo.run_demo \
  --records-path demo/data/patient_windows.jsonl \
  --baseinfo-path demo/data/baseinfo.json \
  --treatment-path demo/data/treatment.json \
  --models-dir demo/models \
  --no-summary \
  --no-reference \
  --no-compensator \
  --output outputs/simulator_only.json
```

Use `--base-model` for a local Qwen3-8B directory or Hub identifier and `--cache-dir` for the model cache location. To override an individual packaged role adapter, use `--correlator-lora-path` or `--compensator-lora-path`.
