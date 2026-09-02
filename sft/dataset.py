import json
import re

import torch
from torch.utils.data import Dataset

SIMULATION_PAIR_PATTERN = re.compile(
    r"([a-zA-Z0-9_\-.][a-zA-Z0-9_\-. \t]*):\s*"
    r"\(([-+eE0-9\.]+),\s*([-+eE0-9\.]+)\)"
)


class LoraPromptDataset(Dataset):
    def __init__(
        self,
        jsonl_path,
        tokenizer,
        system_name,
        baseinfo_path,
        treatment_path,
        physio_ranges,
        max_length=1024,
        max_response_length=512,
    ):
        self.samples = []
        self.processing_class = tokenizer
        self.system_name = system_name
        self.physio_ranges = physio_ranges
        self.max_length = int(max_length)
        self.max_response_length = int(max_response_length)
        with open(baseinfo_path, "r", encoding="utf-8") as f:
            self.baseinfo_dict = json.load(f)
        with open(treatment_path, "r", encoding="utf-8") as f:
            self.treatment_dict = json.load(f)
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                if system_name is not None and f"<system={system_name}>" not in item["prompt"]:
                    continue
                self.samples.append(item)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        prompt = self.samples[idx]["prompt"]
        response = self.samples[idx]["response"]

        def extract_time_range(text):
            match = re.search(r"<ICU Time=([0-9.]+)~([0-9.]+)h>", text)
            if match:
                return float(match.group(1)), float(match.group(2))
            return None, None

        def filter_treatment_by_time(treatment_dict, start_time, end_time):
            filtered = {}
            for drug, records in treatment_dict.items():
                filtered_records = [
                    rec for rec in records
                    if start_time is not None and end_time is not None and start_time <= rec[0] <= end_time
                ]
                if filtered_records:
                    filtered[drug] = filtered_records
            return filtered

        def replace_baseinfo(match):
            pid = match.group(1)
            content = self.baseinfo_dict.get(pid, "")
            if "<baseinfo>" in content:
                return content
            return f"<baseinfo>\n{content}\n</baseinfo>"

        def replace_treatment(match):
            pid = match.group(1)
            treatment = self.treatment_dict.get(pid, {})
            start_time, end_time = extract_time_range(prompt)
            if start_time is not None and end_time is not None:
                treatment = filter_treatment_by_time(treatment, start_time, end_time)
            content = json.dumps(treatment, ensure_ascii=False)
            return f"<treatment>\n{content}\n</treatment>"

        prompt = re.sub(r"<baseinfo_id=(.*?)>", replace_baseinfo, prompt)
        prompt = re.sub(r"<treatment_id=(.*?)>", replace_treatment, prompt)
        if self.system_name is None:
            raise ValueError("system_name is required for Stage-I training.")
        response_variables = [
            match.group(1).strip()
            for match in SIMULATION_PAIR_PATTERN.finditer(response)
        ]
        if not response_variables:
            raise ValueError("The response contains no simulation variables.")
        requested = "\n".join(
            f"{name}: (value, confidence)" for name in response_variables
        )
        prompt += (
            f"\nPredict every {self.system_name} variable and return exactly one <simulation> block.\n"
            f"<simulation>\n{requested}\n</simulation>"
        )

        prompt_ids = self.processing_class(prompt, add_special_tokens=True, truncation=False)["input_ids"]
        response_encoding = self.processing_class(
            response,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        response_ids = response_encoding["input_ids"][: self.max_response_length]
        offsets = response_encoding.get("offset_mapping", [])[: len(response_ids)]
        eos_token_id = getattr(self.processing_class, "eos_token_id", None)
        if eos_token_id is not None and len(response_ids) < self.max_response_length:
            response_ids = response_ids + [eos_token_id]

        available_prompt_length = self.max_length - len(response_ids)
        if available_prompt_length <= 0:
            raise ValueError("max_length must exceed the tokenized response length.")
        if len(prompt_ids) > available_prompt_length:
            prompt_ids = prompt_ids[-available_prompt_length:]

        input_ids = prompt_ids + response_ids
        labels = [-100] * len(prompt_ids) + response_ids
        attention_mask = [1] * len(input_ids)
        pad_id = getattr(self.processing_class, "pad_token_id", 0)
        pad_length = self.max_length - len(input_ids)
        input_ids = input_ids + [pad_id] * pad_length
        labels = labels + [-100] * pad_length
        attention_mask = attention_mask + [0] * pad_length

        value_positions = []
        confidence_positions = []
        value_targets = []
        for match in SIMULATION_PAIR_PATTERN.finditer(response):
            variable = match.group(1).strip()
            lookup_key = variable.split(".", 1)[1].strip() if "." in variable else variable
            bounds = self.physio_ranges.get(variable, self.physio_ranges.get(lookup_key))
            if bounds is None:
                continue
            value_token = self._token_at_character(offsets, match.start(2))
            confidence_token = self._token_at_character(offsets, match.start(3))
            if value_token is None or confidence_token is None:
                continue
            value_anchor = len(prompt_ids) + value_token - 1
            confidence_anchor = len(prompt_ids) + confidence_token - 1
            if value_anchor < 0 or confidence_anchor < 0:
                continue
            minimum = float(bounds["min"])
            maximum = float(bounds["max"])
            span = max(maximum - minimum, 1e-5)
            normalized_value = 10.0 * (float(match.group(2)) - minimum) / span
            value_positions.append(value_anchor)
            confidence_positions.append(confidence_anchor)
            value_targets.append(max(0.0, min(10.0, normalized_value)))

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "value_positions": torch.tensor(value_positions, dtype=torch.long),
            "confidence_positions": torch.tensor(confidence_positions, dtype=torch.long),
            "value_targets": torch.tensor(value_targets, dtype=torch.float32),
        }

    @staticmethod
    def _token_at_character(offsets, character_position):
        for token_index, (start, end) in enumerate(offsets):
            if start <= character_position < end:
                return token_index
        return None


class Stage1DataCollator:
    def __call__(self, features):
        batch = {
            key: torch.stack([feature[key] for feature in features])
            for key in ("input_ids", "attention_mask", "labels")
        }
        max_fields = max((feature["value_targets"].numel() for feature in features), default=0)
        shape = (len(features), max_fields)
        value_positions = torch.full(shape, -1, dtype=torch.long)
        confidence_positions = torch.full(shape, -1, dtype=torch.long)
        value_targets = torch.zeros(shape, dtype=torch.float32)
        field_mask = torch.zeros(shape, dtype=torch.bool)
        for row, feature in enumerate(features):
            count = feature["value_targets"].numel()
            if count == 0:
                continue
            value_positions[row, :count] = feature["value_positions"]
            confidence_positions[row, :count] = feature["confidence_positions"]
            value_targets[row, :count] = feature["value_targets"]
            field_mask[row, :count] = True
        batch.update(
            value_positions=value_positions,
            confidence_positions=confidence_positions,
            value_targets=value_targets,
            field_mask=field_mask,
        )
        return batch


class PromptResponseDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024, max_response_length=512):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.max_response_length = int(max_response_length)
        with open(jsonl_path, "r", encoding="utf-8") as handle:
            for line in handle:
                item = json.loads(line)
                if "prompt" not in item or "response" not in item:
                    raise ValueError("Each JSONL row must contain 'prompt' and 'response'.")
                self.samples.append(item)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        item = self.samples[index]
        prompt_ids = self.tokenizer(
            item["prompt"], add_special_tokens=True, truncation=False
        )["input_ids"]
        response_ids = self.tokenizer(
            item["response"],
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_response_length,
        )["input_ids"]
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_token_id is not None and len(response_ids) < self.max_response_length:
            response_ids.append(eos_token_id)
        available_prompt_length = self.max_length - len(response_ids)
        if available_prompt_length <= 0:
            raise ValueError("max_length must exceed the tokenized response length.")
        prompt_ids = prompt_ids[-available_prompt_length:]
        input_ids = prompt_ids + response_ids
        labels = [-100] * len(prompt_ids) + response_ids
        attention_mask = [1] * len(input_ids)
        pad_length = self.max_length - len(input_ids)
        pad_token_id = getattr(self.tokenizer, "pad_token_id", 0)
        return {
            "input_ids": torch.tensor(
                input_ids + [pad_token_id] * pad_length, dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                attention_mask + [0] * pad_length, dtype=torch.long
            ),
            "labels": torch.tensor(labels + [-100] * pad_length, dtype=torch.long),
        }
