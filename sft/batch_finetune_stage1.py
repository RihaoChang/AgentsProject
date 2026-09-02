import argparse
import subprocess
import sys
from pathlib import Path

SYSTEMS = [
    "Respiratory",
    "Blood",
    "Coagulation",
    "Immune",
    "Nervous",
    "Cardiovascular",
    "Hepatic",
    "Renal",
    "Metabolism and endocrine",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Train all Stage-I Simulator adapters.")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--baseinfo-path", required=True)
    parser.add_argument("--treatment-path", required=True)
    parser.add_argument("--physio-ranges-path", required=True)
    parser.add_argument("--output-dir", default="llm/Stage1_ckpt")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=1024)
    return parser.parse_args()


def main():
    args = parse_args()
    output_root = Path(args.output_dir)
    for system_name in SYSTEMS:
        output_dir = output_root / f"lora_stage1_{system_name}"
        command = [
            sys.executable,
            "-m",
            "sft.finetune_stage1",
            "--model_name",
            "qwen3",
            "--lora",
            "--system_name",
            system_name,
            "--data_path",
            args.data_path,
            "--baseinfo_path",
            args.baseinfo_path,
            "--treatment_path",
            args.treatment_path,
            "--physio_ranges_path",
            args.physio_ranges_path,
            "--output_dir",
            str(output_dir),
            "--batch_size",
            str(args.batch_size),
            "--epochs",
            str(args.epochs),
            "--lr",
            str(args.learning_rate),
            "--max_length",
            str(args.max_length),
            "--fp16",
        ]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
