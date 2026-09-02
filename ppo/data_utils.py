import json
import random
import re
from collections import defaultdict

from torch.utils.data import Dataset, Sampler


class WindowPromptDataLoader:
    def __init__(self, prompt_path="data/processed/lora_train.jsonl"):
        self.samples = []
        with open(prompt_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                pid = None
                m = re.search(r"<baseinfo_id=(.*?)>", item['prompt'])
                if m:
                    pid = m.group(1)
                item['patient'] = pid
                time_matches = re.findall(
                    r"<ICU Time=([0-9.]+)(?:~([0-9.]+))?h>", item["prompt"]
                )
                if time_matches:
                    start, end = time_matches[-1]
                    item["end_time"] = float(end or start)
                else:
                    item["end_time"] = float(item.get("end_time", 0))
                self.samples.append(item)
        self.samples.sort(key=lambda x: (x['patient'], x.get('end_time', 0)))
        self.patients = sorted(
            {sample['patient'] for sample in self.samples if sample['patient'] is not None}
        )
    def get_patient_windows(self, patient):
        return [s for s in self.samples if s['patient'] == patient]
    def get_state(self, patient, step):
        windows = self.get_patient_windows(patient)
        if step < len(windows):
            sample = windows[step]
            return {
                'prompt': sample['prompt'],
                'response': sample['response'],
                'patient': patient,
                'end_time': sample.get('end_time', 0),
                'treatment': sample.get('treatment', None)
            }
        else:
            return None
    def get_ground_truth(self, patient, step):
        windows = self.get_patient_windows(patient)
        if step < len(windows):
            return windows[step]['response']
        else:
            return None

class PromptDataset(Dataset):
    def __init__(
        self,
        data_loader,
        system_name,
        baseinfo_path="data/processed/baseinfo.json",
        treatment_path="data/processed/treatment.json",
    ):
        self.data_loader = data_loader
        self.samples = []
        with open(baseinfo_path, "r", encoding="utf-8") as f:
            self.baseinfo_dict = json.load(f)
        with open(treatment_path, "r", encoding="utf-8") as f:
            self.treatment_dict = json.load(f)
        for patient in data_loader.patients:
            windows = data_loader.get_patient_windows(patient)
            for step_index, sample in enumerate(windows):
                prompt = sample['prompt']
                m = re.search(r"<system=([^>]+)>", prompt)
                sys_name = m.group(1).strip() if m else None
                if system_name is not None and sys_name != system_name:
                    continue
                def replace_baseinfo(match):
                    pid = match.group(1)
                    return ("<baseinfo>\n")+self.baseinfo_dict.get(pid, "")+("\n</baseinfo>")
                def replace_treatment(match, current_prompt=prompt):
                    pid = match.group(1)
                    treatment = self.treatment_dict.get(pid, {})
                    if not treatment:
                        return "<treatment>\n</treatment>"
                    lines = ["<treatment>"]
                    time_matches = re.findall(
                        r"<ICU Time=([0-9.]+)(?:~([0-9.]+))?h>", current_prompt
                    )
                    if time_matches:
                        window_start, window_end = time_matches[-1]
                        window_start = float(window_start)
                        window_end = float(window_end or window_start)
                    else:
                        window_start = window_end = None
                    for drug, records in treatment.items():
                        if window_start is not None:
                            records = [
                                rec for rec in records
                                if window_start <= float(rec[0]) <= window_end
                            ]
                        if not records:
                            continue
                        rec_strs = [f"[{rec[0]}, {rec[1]}]" for rec in records]
                        line = f"{drug}: {', '.join(rec_strs)}"
                        lines.append(line)
                    lines.append("</treatment>")
                    return "\n".join(lines)
                prompt_full = re.sub(r"<baseinfo_id=(.*?)>", replace_baseinfo, prompt)
                prompt_full = re.sub(r"<treatment_id=(.*?)>", replace_treatment, prompt_full)
                self.samples.append({
                    "text": prompt_full,
                    "gt": sample['response'],
                    "patient_id": patient,
                    "system_name": sys_name,
                    "t": sample.get("end_time", step_index),
                    "step_index": step_index,
                })
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        return self.samples[idx]

class PatientSequentialSampler(Sampler):
    def __init__(self, dataset):
        self.patient_indices = defaultdict(list)
        for idx, sample in enumerate(dataset.samples):
            self.patient_indices[sample["patient_id"]].append((sample["t"], idx))
        for pid in self.patient_indices:
            self.patient_indices[pid].sort(key=lambda x: x[0])
        self.patient_ids = list(self.patient_indices.keys())
        random.shuffle(self.patient_ids)
        self.indices = []
        for pid in self.patient_ids:
            self.indices.extend([idx for t, idx in self.patient_indices[pid]])
    def __iter__(self):
        return iter(self.indices)
    def __len__(self):
        return len(self.indices)
