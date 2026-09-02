# Organ-Agents

Organ-Agents provides Stage-I Simulator training, Stage-II Analyzer and Compensator supervised training, Stage-II Correlator PPO training, and serial multi-agent inference.

## Environment

The software environment is Ubuntu 22.04, Python 3.12.3, CUDA 12.4, PyTorch 2.5.1, Transformers 4.57.6, PEFT 0.20.0, and Accelerate 1.14.0. Training requires an NVIDIA GPU. The paper configuration used one NVIDIA H20 GPU with 96 GB memory.

```bash
conda env create -f environment.yml
conda activate organ-agents
```

For a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

The repository root contains only documentation and environment files; source code is organized under `agents/`, `demo/`, `ppo/`, `protocols/`, and `sft/`.

## Required data

Training data are not distributed. One de-identified patient instance is included under `demo/data` for inference. Training uses the following files:

- `data/processed/lora_train.jsonl`: Simulator and Correlator records with `prompt` and `response` fields.
- `data/processed/analyzer_train.jsonl`: Analyzer records with `prompt`, `response`, and metadata fields.
- `data/processed/compensator_train.jsonl`: Compensator records with `prompt`, `response`, and metadata fields.
- `data/processed/baseinfo.json`: patient identifiers mapped to demographic text.
- `data/processed/treatment.json`: patient identifiers mapped to treatment event arrays.
- `data/processed/physio_ranges.json`: variable names mapped to `min` and `max` values.
- `data/Raw_MIMIC/sys_ind_mapping.csv`: `System` and `Variable` columns defining the variable table.

Each prompt contains `<baseinfo_id>`, `<system>`, `<ICU Time>`, and `<treatment_id>` tags. Simulator responses contain one complete `<simulation>` block. Analyzer responses contain one complete `<summary>` block. Compensator responses contain one complete `<residual>` block.

## Stage-I Simulator training

Train one system:

```bash
python -m sft.finetune_stage1 \
  --model_name qwen3 \
  --lora \
  --system_name Respiratory \
  --data_path data/processed/lora_train.jsonl \
  --baseinfo_path data/processed/baseinfo.json \
  --treatment_path data/processed/treatment.json \
  --physio_ranges_path data/processed/physio_ranges.json \
  --output_dir llm/Stage1_ckpt/lora_stage1_Respiratory \
  --batch_size 4 \
  --epochs 3 \
  --fp16
```

Train all nine systems:

```bash
python -m sft.batch_finetune_stage1 \
  --data-path data/processed/lora_train.jsonl \
  --baseinfo-path data/processed/baseinfo.json \
  --treatment-path data/processed/treatment.json \
  --physio-ranges-path data/processed/physio_ranges.json \
  --output-dir llm/Stage1_ckpt
```

## Stage-II auxiliary-agent training

```bash
python -m sft.finetune_stage2_auxiliary \
  --agent analyzer \
  --data-path data/processed/analyzer_train.jsonl \
  --output-dir llm/Stage2_ckpt/analyzer \
  --fp16

python -m sft.finetune_stage2_auxiliary \
  --agent compensator \
  --data-path data/processed/compensator_train.jsonl \
  --output-dir llm/Stage2_ckpt/compensator \
  --fp16
```

## Stage-II Correlator training

```bash
python -m ppo.ppo_trainer \
  --data-path data/processed/lora_train.jsonl \
  --baseinfo-path data/processed/baseinfo.json \
  --treatment-path data/processed/treatment.json \
  --variable-mapping-path data/Raw_MIMIC/sys_ind_mapping.csv \
  --physio-ranges-path data/processed/physio_ranges.json \
  --stage1-checkpoint-dir llm/Stage1_ckpt \
  --analyzer-checkpoint llm/Stage2_ckpt/analyzer \
  --output-dir llm/Stage2_ckpt
```

The Correlator output is saved to `llm/Stage2_ckpt/correlator`. The three role adapters—Analyzer, Correlator, and Compensator—contain matching `adapter_role.json` metadata. The nine system-specific Simulator adapters are identified by their model-directory names and intentionally do not contain role metadata.

## Serial inference

The demo README contains the input schema and deployment details. From the repository root, run complete inference with:

```bash
python -m demo.run_demo \
  --records-path demo/data/patient_windows.jsonl \
  --baseinfo-path demo/data/baseinfo.json \
  --treatment-path demo/data/treatment.json \
  --models-dir demo/models \
  --output outputs/inference.json
```
