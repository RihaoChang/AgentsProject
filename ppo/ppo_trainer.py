import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from agents.analyzer_agent_llm import AnalyzerAgent
from agents.correlator_agent import CorrelatorAgent
from agents.simulator_agent import SimulatorAgent
from ppo.data_utils import (
    PatientSequentialSampler,
    PromptDataset,
    WindowPromptDataLoader,
)
from ppo.my_ppo_trainer import MyPPOTrainer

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


@dataclass
class Stage2Config:
    learning_rate: float = 1e-5
    batch_size: int = 8
    max_grad_norm: float = 1.0
    max_sequence_length: int = 1024
    max_new_tokens: int = 256
    clip_range: float = 0.2
    sparsity_coefficient: float = 0.015
    entropy_coefficient: float = 0.005
    baseline_alpha: float = 0.9
    ppo_epochs: int = 4
    invalid_action_reward: float = -1.0
    missing_prediction_penalty: float = 100.0
    data_path: str = "data/processed/lora_train.jsonl"


class SimulatorRewardModel(torch.nn.Module):
    def __init__(self, simulator, missing_prediction_penalty=100.0):
        super().__init__()
        self.simulator = simulator
        self.missing_prediction_penalty = float(missing_prediction_penalty)

    def forward(self, prompts, references, ground_truth_blocks):
        enhanced = self.simulator.predict(prompts, reference_list=references)
        local_only = self.simulator.predict(
            prompts, reference_list=[None] * len(prompts)
        )
        ground_truth = [
            self.simulator.extract_simulation_blocks(block)
            for block in ground_truth_blocks
        ]
        rewards = []
        for local_text, enhanced_text, target_text in zip(
            local_only, enhanced, ground_truth
        ):
            target = self.simulator.parse_prediction_text(target_text)
            local_loss = self.simulator.compute_value_mse(
                self.simulator.parse_prediction_text(local_text),
                target,
                missing_penalty=self.missing_prediction_penalty,
            )
            enhanced_loss = self.simulator.compute_value_mse(
                self.simulator.parse_prediction_text(enhanced_text),
                target,
                missing_penalty=self.missing_prediction_penalty,
            )
            rewards.append(local_loss - enhanced_loss)
        return torch.tensor(
            rewards, dtype=torch.float32, device=self.simulator.device
        )


def build_collate_fn():
    def collate(batch):
        ordered = sorted(batch, key=lambda item: (item["patient_id"], item["t"]))
        return {
            "gt": [item["gt"] for item in ordered],
            "patient_id": [item["patient_id"] for item in ordered],
            "system_name": [item["system_name"] for item in ordered],
            "t": [item["t"] for item in ordered],
            "samples": ordered,
        }

    return collate


def read_variable_table(path):
    table = defaultdict(list)
    with open(path, "r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            table[row["System"].strip()].append(row["Variable"].strip())
    return dict(table)


def train_stage2(args):
    config = Stage2Config(
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        ppo_epochs=args.ppo_epochs,
        invalid_action_reward=args.invalid_action_reward,
        missing_prediction_penalty=args.missing_prediction_penalty,
        data_path=args.data_path,
    )
    variable_table = read_variable_table(args.variable_mapping_path)
    window_loader = WindowPromptDataLoader(args.data_path)
    analyzer = AnalyzerAgent(
        config={"model_name": "qwen3"},
        lora_ckpt_path=args.analyzer_checkpoint,
        eval=True,
    )
    correlator = CorrelatorAgent(
        config={"model_name": "qwen3"},
        lora_ckpt_path=args.correlator_checkpoint,
        lora=True,
        eval=False,
    )
    collate_fn = build_collate_fn()

    for system_name in SYSTEMS:
        dataset = PromptDataset(
            window_loader,
            system_name,
            baseinfo_path=args.baseinfo_path,
            treatment_path=args.treatment_path,
        )
        sampler = PatientSequentialSampler(dataset)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            collate_fn=collate_fn,
        )
        simulator = SimulatorAgent(
            {},
            system_name=system_name,
            lora_ckpt_dir=args.stage1_checkpoint_dir,
            eval=True,
            physio_ranges_path=args.physio_ranges_path,
        )
        trainer = MyPPOTrainer(
            model=correlator.model,
            tokenizer=correlator.tokenizer,
            reward_model=SimulatorRewardModel(
                simulator,
                missing_prediction_penalty=config.missing_prediction_penalty,
            ),
            dataloader=dataloader,
            ppo_config=config,
            analyzer=analyzer,
            correlator=correlator,
            all_variable_set=variable_table,
            system_name=system_name,
            log_dir=str(Path(args.output_dir) / "tensorboard" / system_name),
        )
        trainer.train(num_epochs=args.epochs)
        del simulator, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    correlator.model.save_pretrained(str(output_dir / "correlator"))
    (output_dir / "correlator" / "adapter_role.json").write_text(
        json.dumps(
            {
                "role": "correlator",
                "training_objective": "ppo_reference_selection",
                "reward": "range_normalized_value_mse_improvement",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Stage-II Correlator.")
    parser.add_argument("--data-path", default="data/processed/lora_train.jsonl")
    parser.add_argument("--baseinfo-path", default="data/processed/baseinfo.json")
    parser.add_argument("--treatment-path", default="data/processed/treatment.json")
    parser.add_argument(
        "--variable-mapping-path", default="data/Raw_MIMIC/sys_ind_mapping.csv"
    )
    parser.add_argument(
        "--physio-ranges-path", default="data/processed/physio_ranges.json"
    )
    parser.add_argument("--stage1-checkpoint-dir", default="llm/Stage1_ckpt")
    parser.add_argument("--analyzer-checkpoint", required=True)
    parser.add_argument("--correlator-checkpoint", default=None)
    parser.add_argument("--output-dir", default="outputs/Stage2_ckpt")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--invalid-action-reward", type=float, default=-1.0)
    parser.add_argument("--missing-prediction-penalty", type=float, default=100.0)
    return parser.parse_args()


if __name__ == "__main__":
    train_stage2(parse_args())
