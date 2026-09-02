import json
import os
import re

import torch

from protocols.reward_protocol import compute_range_normalized_value_mse
from sft.model_loader import load_model_and_tokenizer


class SimulatorAgent:
    def __init__(self, config, system_name, lora_ckpt_dir="llm/Stage1_ckpt", eval=True, physio_ranges_path="data/processed/physio_ranges.json"):
        self.config = config

        lora_ckpt_path = os.path.join(lora_ckpt_dir, f"lora_stage1_{system_name}")
        self.model, self.tokenizer = load_model_and_tokenizer(
            model_name='qwen3',
            lora=True,
            lora_weights_path=lora_ckpt_path,
            is_trainable=not eval,
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if eval:
            self.model.eval()
        else:
            self.model.train()
        self.system_name = system_name
        
        with open(physio_ranges_path, 'r', encoding='utf-8') as f:
            self.physio_ranges = json.load(f)

    def predict(self, input_data_list, reference_list=None, max_new_tokens=512):
        prompts = []
        if reference_list is None:
            reference_list = [None] * len(input_data_list)
        for i, input_data in enumerate(input_data_list):
            ref = reference_list[i]
            if isinstance(input_data, (tuple, list)):
                prompt = self.format_prompt(*input_data, reference=ref)
            else:
                prompt = self.format_prompt(input_data, reference=ref)
            prompts.append(prompt)
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        if not isinstance(outputs, torch.Tensor):
            outputs = outputs[0]
        input_length = inputs["input_ids"].shape[1]
        responses = self.tokenizer.batch_decode(outputs[:, input_length:], skip_special_tokens=True)
        return [self.extract_simulation_blocks(resp) for resp in responses]

    def extract_simulation_blocks(self, response):
        blocks = re.findall(r"<simulation>(.*?)</simulation>", response, flags=re.DOTALL)
        if blocks:
            res_str = blocks[-1].strip('\n')
        else:
            res_str = response
        return res_str

    def parse_prediction_text(self, text: str) -> dict:
        result = {}
        lines = text.strip().splitlines()
        for line in lines:
            try:
                var, val = line.split(':', 1)
                var = var.strip()
                val = val.strip().strip('()')
                value, conf = map(float, val.split(','))
                result[var] = (value, conf)
            except (TypeError, ValueError):
                continue
        return result

    def compute_value_mse(self, pred_dict: dict, gt_dict: dict, missing_penalty=100.0) -> float:
        return compute_range_normalized_value_mse(
            prediction=pred_dict,
            ground_truth=gt_dict,
            physiological_ranges=self.physio_ranges,
            missing_penalty=missing_penalty,
        )

    def format_prompt(self, *args, reference=None):
        prompt_parts = []
        for x in args:
            if x is None:
                continue
            if isinstance(x, list):
                for item in x:
                    prompt_parts.append(str(item))
            else:
                prompt_parts.append(str(x))
        if reference is not None and len(reference) > 0:
            prompt_parts.append(str(reference))
        context = "\n".join(prompt_parts)
        variables = []
        prefix = f"{self.system_name}."
        for line in context.splitlines():
            if line.startswith(prefix) and ":" in line:
                name = line.split(":", 1)[0].strip()
                if name not in variables:
                    variables.append(name)
        if not variables:
            raise ValueError(f"No {self.system_name} variables are present in the prompt.")
        requested = "\n".join(
            f"{name}: (value, confidence)" for name in variables
        )
        return (
            context
            + f"\nPredict every {self.system_name} variable and return exactly one <simulation> block."
            + f"\n<simulation>\n{requested}\n</simulation>"
        )
