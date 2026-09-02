import json
import re
from collections import defaultdict

import torch

from protocols.reference_protocol import parse_reference_action
from sft.model_loader import load_model_and_tokenizer


class CorrelatorAgent:
    def __init__(self, config=None, lora_ckpt_path=None, lora=True, eval=False):
        config = config or {}
        self.config = config
        self.model, self.tokenizer = load_model_and_tokenizer(
            model_name=config.get("model_name", "qwen3"),
            lora=lora,
            lora_weights_path=lora_ckpt_path,
            is_trainable=not eval,
        )
        self.model.eval() if eval else self.model.train()
        self.device = getattr(self.model, "device", torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

    def generate(self, prompt, max_new_tokens=512):
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        generated_ids = outputs[0, inputs["input_ids"].shape[1]:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return response

    def parse_reference_action(self, response: str, target_system: str, all_variable_set: dict):
        return parse_reference_action(response, target_system, all_variable_set)

    def build_reference_block_from_prompt(self, valid_refs, patient_id, time_tag, prompt_path="data/processed/lora_train.jsonl"):
        if not valid_refs:
            return "<reference>\n</reference>"
        system_to_vars = defaultdict(list)
        for full_var in valid_refs:
            if '.' not in full_var:
                continue
            system, _ = full_var.split('.', 1)
            system_to_vars[system].append(full_var)

        matched_vars = []
        with open(prompt_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                prompt = item['prompt']

                m1 = re.search(r"<baseinfo_id=(.*?)>", prompt)
                m2 = re.search(r"<system=(.*?)>", prompt)
                m3 = re.findall(r"<ICU Time=[^>]+>", prompt)
                if not (m1 and m2 and m3):
                    continue

                current_patient = m1.group(1)
                current_system = m2.group(1)

                if (current_patient == patient_id) and (time_tag in m3) and (current_system in system_to_vars):
                    block_match = re.search(r"<ICU Time=.*?>.*?<treatment_id=.*?>", prompt, flags=re.DOTALL)
                    if block_match is None:
                        continue

                    def strip_first_last_tags(text):
                        return re.sub(r"^<[^>]+>\n?|<[^>]+>$", "", text.strip())
                    
                    block = strip_first_last_tags(block_match.group(0))

                    def extract_variable_lines(block: str, target_vars: list[str]) -> list[str]:
                        lines = block.strip().splitlines()
                        target_set = set(target_vars)
                        matched_lines = []
                        for line in lines:
                            for var in target_set:
                                if line.startswith(f"{var}:"):
                                    matched_lines.append(line)
                                    break
                        return matched_lines
                    
                    target_vars = system_to_vars[current_system]
                    matches = extract_variable_lines(block, target_vars)

                    if matches:
                        matched_vars.append(matches)
        if len(matched_vars) > 0:
            reference_block = "<reference>\n" + "\n".join([item for sublist in matched_vars for item in sublist]) + "\n</reference>"
            return reference_block
        return "<reference>\n</reference>"
