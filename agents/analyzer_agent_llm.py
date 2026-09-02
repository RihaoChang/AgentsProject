import re

import torch

from sft.model_loader import load_model_and_tokenizer


class AnalyzerAgent:
    def __init__(self, config=None, lora_ckpt_path=None, eval=True):
        config = config or {}
        self.config = config
        lora_ckpt_path = lora_ckpt_path or config.get("lora_ckpt_path")
        self.model, self.tokenizer = load_model_and_tokenizer(
            model_name=config.get("model_name", "qwen3"),
            lora=bool(lora_ckpt_path),
            lora_weights_path=lora_ckpt_path,
            is_trainable=not eval,
        )
        self.model.eval() if eval else self.model.train()
        self.device = getattr(self.model, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.history_summary = {}

    def build_system_history(self, patient_id, system_name, end_time):
        history = []
        if patient_id in self.history_summary and system_name in self.history_summary[patient_id]:
            for t, summ in self.history_summary[patient_id][system_name]:
                if t < end_time:
                    history.append(summ)
                else:
                    raise ValueError(f"HISTORY NEEDS REINITIALIZATION! End_time {t} >= {end_time} for patient {patient_id} and system {system_name}")
        return history

    def summarize(self, sample):
        patient_id = sample['patient_id']
        system_name = sample['system_name']
        end_time = sample['end_time']
        prompt = sample['prompt']
        history = self.build_system_history(patient_id, system_name, end_time)
        full_prompt = self.format_prompt(history, prompt, end_time)
        inputs = self.tokenizer(full_prompt, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        prompt_length = inputs["input_ids"].shape[1]
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=128)
        generated_ids = outputs[0][prompt_length:]
        decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        blocks = re.findall(r"<summary>(.*?)</summary>", decoded, flags=re.DOTALL)
        summary_content = blocks[-1].strip() if blocks else decoded
        cumulative_summary = "\n".join(history + [summary_content])
        summary = f"<summary>\n{cumulative_summary}\n</summary>"
        if patient_id not in self.history_summary:
            self.history_summary[patient_id] = {}
        if system_name not in self.history_summary[patient_id]:
            self.history_summary[patient_id][system_name] = []
        self.history_summary[patient_id][system_name].append(
            (end_time, summary_content)
        )
        return summary

    def format_prompt(self, history, current_prompt, end_time):
        prompt = current_prompt
        if history:
            prompt += "\n<sum-his>\n" + "\n".join(history) + "\n</sum-his>\n"
        prompt += (f"\nPlease summarize the trend for each variable up to the current time, {end_time} h. "
                   "For each variable, choose one of the following event types: [rise, fall, fluctuate, no change]. "
                   "Return exactly one <summary> block containing the time, full variable name, event type, and final value for every variable.")
        return prompt

    def clear_history(self):
        self.history_summary = {}
