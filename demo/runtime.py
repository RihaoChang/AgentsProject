import gc
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from protocols.compensation_protocol import CompensationHistory, build_compensator_prompt
from protocols.reference_protocol import parse_reference_action

SYSTEM_ORDER = [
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

ADAPTER_DIR_NAMES = {
    "Respiratory": "respiratory",
    "Blood": "blood",
    "Coagulation": "coagulation",
    "Immune": "immune",
    "Nervous": "nervous",
    "Cardiovascular": "cardiovascular",
    "Hepatic": "hepatic",
    "Renal": "renal",
    "Metabolism and endocrine": "metabolism_endocrine",
}

MAX_HISTORY_STEPS = 6
COMPENSATION_CONFIDENCE_THRESHOLD = 0.7


@dataclass
class GenerationResult:
    new_text: str
    full_text: str


def extract_time_range(prompt):
    match = re.search(r"<ICU Time=([0-9.]+)~([0-9.]+)h>", prompt)
    if match is None:
        raise ValueError("Every prompt must contain <ICU Time=start~endh>.")
    return float(match.group(1)), float(match.group(2))


def extract_tag_block(text, tag):
    blocks = re.findall(
        rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>", text, flags=re.DOTALL
    )
    return blocks[-1].strip() if blocks else ""


def parse_prompt_series(prompt):
    series = {}
    for line in prompt.splitlines():
        match = re.match(r"\s*([^:]+):\s*\[(.*?)\]\s*$", line.strip())
        if match is None:
            continue
        key = match.group(1).strip()
        values = []
        for raw_value in match.group(2).split(","):
            raw_value = raw_value.strip()
            if not raw_value:
                continue
            try:
                value = float(raw_value)
            except ValueError:
                continue
            if math.isfinite(value):
                values.append(value)
        if values:
            series[key] = values[-MAX_HISTORY_STEPS:]
    return series


def parse_prediction_text(text, target_system):
    content = extract_tag_block(text, "simulation") or text
    result = {}
    prefix = f"{target_system}."
    for raw_line in content.splitlines():
        match = re.fullmatch(
            r"\s*([^:]+):\s*\(([^,]+),\s*([^)]+)\)\s*", raw_line
        )
        if match is None:
            continue
        key = match.group(1).strip()
        if not key.startswith(prefix):
            continue
        try:
            value = float(match.group(2).strip())
            confidence = float(match.group(3).strip())
        except ValueError:
            continue
        if math.isfinite(value) and math.isfinite(confidence):
            result[key] = (value, confidence)
    return result


def parse_residual_text(text, target_system):
    content = extract_tag_block(text, "residual") or text
    result = {}
    prefix = f"{target_system}."
    for raw_line in content.splitlines():
        match = re.fullmatch(r"\s*([^:]+):\s*\(([^)]*)\)\s*", raw_line)
        if match is None:
            continue
        key = match.group(1).strip()
        if not key.startswith(prefix):
            continue
        raw_value = match.group(2).strip()
        if raw_value.lower() == "null" or not raw_value:
            result[key] = None
            continue
        try:
            value = float(raw_value)
        except ValueError:
            continue
        result[key] = value if math.isfinite(value) else None
    return result


class InferenceRepository:
    def __init__(self, records_path, baseinfo_path, treatment_path):
        self.baseinfo = self._read_json(baseinfo_path)
        self.treatment = self._read_json(treatment_path)
        self.records = self._read_records(records_path)

    @staticmethod
    def _read_json(path):
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise TypeError(f"Expected a JSON object in {path}.")
        return payload

    @staticmethod
    def _parse_identity(prompt):
        patient_match = re.search(r"<baseinfo_id=(.*?)>", prompt)
        system_match = re.search(r"<system=([^>]+)>", prompt)
        time_match = re.search(r"<ICU Time=([0-9.]+~[0-9.]+h)>", prompt)
        if patient_match is None or system_match is None or time_match is None:
            raise ValueError(
                "Each record prompt must contain baseinfo_id, system, and ICU Time tags."
            )
        return (
            patient_match.group(1),
            system_match.group(1).strip(),
            time_match.group(1),
        )

    def _read_records(self, path):
        records = {}
        with open(path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                item = json.loads(line)
                prompt = item.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"Record {line_number} has no prompt string.")
                patient_id, system_name, time_window = self._parse_identity(prompt)
                patient_records = records.setdefault(patient_id, {})
                window_records = patient_records.setdefault(time_window, {})
                if system_name in window_records:
                    raise ValueError(
                        f"Duplicate record for {patient_id}, {time_window}, {system_name}."
                    )
                window_records[system_name] = prompt
        if not records:
            raise ValueError("The records file contains no inference records.")
        return records

    def patient_ids(self):
        return sorted(self.records)

    def time_windows(self, patient_id):
        if patient_id not in self.records:
            raise KeyError(f"Patient {patient_id!r} is absent from the records file.")
        return sorted(
            self.records[patient_id],
            key=lambda value: tuple(float(part.rstrip("h")) for part in value.split("~")),
        )

    def systems(self, patient_id, time_window):
        available = self.records[patient_id][time_window]
        ordered = [name for name in SYSTEM_ORDER if name in available]
        return ordered + sorted(name for name in available if name not in ordered)

    def initial_state(self, patient_id, time_window, system_name):
        prompt = self.records[patient_id][time_window][system_name]
        state = parse_prompt_series(prompt)
        if not state:
            raise ValueError(
                f"No variable history found for {patient_id}, {time_window}, {system_name}."
            )
        return state

    def build_context(self, patient_id, system_name, time_window, state):
        lines = [
            f"<baseinfo>\n{self.baseinfo.get(patient_id, '')}\n</baseinfo>",
            f"<system={system_name}>",
            f"<ICU Time={time_window}>",
        ]
        lines.extend(
            f"{key}: [{', '.join(str(value) for value in values)}]"
            for key, values in state.items()
        )
        start_time, end_time = extract_time_range(lines[2])
        treatment_lines = ["<treatment>"]
        for drug, administrations in self.treatment.get(patient_id, {}).items():
            selected = [
                record
                for record in administrations
                if start_time <= float(record[0]) <= end_time
            ]
            if selected:
                values = ", ".join(f"[{record[0]}, {record[1]}]" for record in selected)
                treatment_lines.append(f"{drug}: {values}")
        treatment_lines.append("</treatment>")
        lines.extend(treatment_lines)
        return "\n".join(lines)

    @staticmethod
    def reference_block(states, selected_references):
        lines = []
        for full_name in selected_references:
            for variables in states.values():
                if full_name in variables:
                    values = ", ".join(str(value) for value in variables[full_name])
                    lines.append(f"{full_name}: [{values}]")
                    break
        return "<reference>\n" + "\n".join(lines) + "\n</reference>"


class RuleAnalyzer:
    def __init__(self):
        self.history = {}

    def clear_history(self):
        self.history = {}

    @staticmethod
    def _sign(value):
        return 1 if value > 0 else -1 if value < 0 else 0

    def _first_event(self, values, delta=1e-6):
        if max(values) - min(values) < delta:
            return "remain stable"
        differences = [right - left for left, right in zip(values, values[1:])]
        signs = [self._sign(value) for value in differences]
        sign_changes = sum(left != right for left, right in zip(signs, signs[1:]))
        if values[0] == values[-1] and sign_changes >= 2:
            return "fluctuate"
        if any(value > 0 for value in differences) and values[-1] > values[0] + delta:
            return "rise"
        if any(value < 0 for value in differences) and values[-1] < values[0] - delta:
            return "fall"
        return "unknown"

    def _is_fluctuating(self, values):
        if len(values) < 2 or values[0] != values[-1]:
            return False
        equal_count = sum(value == values[-1] for value in values)
        if equal_count - 2 <= (0.5 * (len(values) - 2)) // 1:
            return False
        differences = [right - left for left, right in zip(values, values[1:])]
        signs = [self._sign(value) for value in differences]
        sign_changes = sum(left != right for left, right in zip(signs, signs[1:]))
        return max(values) - min(values) > 1e-2 and sign_changes >= 2

    def _event(self, history, values, delta=1e-6):
        if not history:
            return self._first_event(values, delta)
        if self._is_fluctuating(values):
            return "fluctuate"
        if len(values) >= 3 and values[-1] == values[-2] == values[-3]:
            return "remain stable"
        if values[-1] > values[-2] + delta:
            return "rise"
        if values[-1] < values[-2] - delta:
            return "fall"
        return "unknown"

    def summarize(self, patient_id, system_name, end_time, context):
        prefix = f"{system_name}."
        variables = {}
        for line in context.splitlines():
            match = re.match(r"\s*([^:]+):\s*\[(.*?)\]\s*$", line)
            if match is None:
                continue
            key = match.group(1).strip()
            if not key.startswith(prefix):
                continue
            values = []
            for raw_value in match.group(2).split(","):
                try:
                    value = float(raw_value.strip())
                except ValueError:
                    continue
                if math.isfinite(value):
                    values.append(value)
            if values:
                variables[key] = values
        system_history = self.history.setdefault(patient_id, {}).setdefault(
            system_name, {}
        )
        for key, values in variables.items():
            events = system_history.get(key, [])
            event = self._event(events, values)
            current_value = values[-1]
            if events and events[-1]["event"] == event:
                events[-1]["end_time"] = end_time
                events[-1]["value"] = current_value
            else:
                events.append(
                    {"end_time": end_time, "value": current_value, "event": event}
                )
            system_history[key] = events
        times = sorted(
            {
                event["end_time"]
                for events in system_history.values()
                for event in events
            }
        )
        lines = []
        for timestamp in times:
            states = []
            for key, events in system_history.items():
                for event in events:
                    if event["end_time"] <= timestamp:
                        states.append(
                            f"{key} {event['event']} at {event['value']}"
                        )
            if states:
                lines.append(f"T={timestamp}, " + "; ".join(states))
        return "<summary>\n" + "\n".join(lines) + "\n</summary>"


def clean_reference_line(line):
    line = line.strip().strip("`").strip()
    line = re.sub(r"^[-*•]+\s*", "", line)
    line = re.sub(r"^\d+[\.)]\s*", "", line)
    return line.strip()


def deduplicate(items):
    seen = set()
    result = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def reference_variants(phrase):
    phrase = phrase.strip().strip(",.;:")
    if not phrase:
        return []
    variants = [phrase]
    if " and " in phrase:
        left, right = phrase.split(" and ", 1)
        left = left.strip().strip(",.;:")
        right = right.strip().strip(",.;:")
        variants.extend(value for value in (left, right) if value)
        left_tokens = left.split()
        right_tokens = right.split()
        if left_tokens and right_tokens:
            variants.append(" ".join(left_tokens[:-1] + right_tokens))
    return deduplicate(variants)


def recover_reference_names(candidate_variables, raw_output):
    lookup = {
        system_name: [item.split(".", 1)[1] for item in variables]
        for system_name, variables in candidate_variables.items()
    }
    texts = []
    tagged = extract_tag_block(raw_output, "reference")
    if tagged:
        texts.append(tagged)
    if raw_output:
        texts.append(raw_output)
    references = []
    seen = set()

    def add_reference(full_name):
        if full_name not in seen:
            seen.add(full_name)
            references.append(full_name)

    for text in texts:
        for raw_line in text.splitlines():
            line = clean_reference_line(raw_line)
            if "." not in line:
                continue
            line = re.split(r"\s*[:;]\s*", line, maxsplit=1)[0].strip()
            if "." not in line:
                continue
            system_name, phrase = line.split(".", 1)
            system_name = system_name.strip()
            if system_name not in lookup:
                continue
            for variant in reference_variants(phrase):
                exact = [
                    name
                    for name in lookup[system_name]
                    if name.lower() == variant.lower()
                ]
                if len(exact) == 1:
                    add_reference(f"{system_name}.{exact[0]}")
                    continue
                prefix = [
                    name
                    for name in lookup[system_name]
                    if name.lower().startswith(variant.lower())
                ]
                if len(prefix) == 1:
                    add_reference(f"{system_name}.{prefix[0]}")
    for text in texts:
        positions = []
        lowered = text.lower()
        for system_name, variables in lookup.items():
            for variable_name in variables:
                full_name = f"{system_name}.{variable_name}"
                position = lowered.find(full_name.lower())
                if position >= 0:
                    positions.append((position, full_name))
        for _, full_name in sorted(positions):
            add_reference(full_name)
    return references


class SerialModelRuntime:
    def __init__(self, base_model, cache_dir=None):
        self.base_model = base_model
        self.cache_dir = cache_dir
        self.model = None
        self.tokenizer = None
        self.adapter_names = {}
        self.active_adapter_path = None

    def load_base_model(self):
        if self.model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model,
            cache_dir=self.cache_dir,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            cache_dir=self.cache_dir,
            trust_remote_code=True,
            dtype=dtype,
            device_map="auto",
        )
        self.model.eval()
        generation_config = getattr(self.model, "generation_config", None)
        if generation_config is not None:
            generation_config.do_sample = False
            generation_config.temperature = None
            generation_config.top_p = None
            generation_config.top_k = None

    def activate_adapter(self, adapter_path):
        from peft import PeftModel

        self.load_base_model()
        resolved = str(Path(adapter_path).resolve())
        if resolved == self.active_adapter_path:
            return
        if resolved not in self.adapter_names:
            adapter_name = f"adapter_{len(self.adapter_names)}"
            if isinstance(self.model, PeftModel):
                self.model.load_adapter(resolved, adapter_name=adapter_name)
            else:
                self.model = PeftModel.from_pretrained(
                    self.model, resolved, adapter_name=adapter_name
                )
            self.adapter_names[resolved] = adapter_name
        self.model.set_adapter(self.adapter_names[resolved])
        self.model.eval()
        self.active_adapter_path = resolved

    def generate(self, prompt, adapter_path, max_new_tokens):
        self.activate_adapter(adapter_path)
        messages = [{"role": "user", "content": prompt}]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        )
        input_ids = inputs["input_ids"].to(self.model.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        new_text = self.tokenizer.decode(
            outputs[0][input_ids.shape[1]:], skip_special_tokens=True
        ).strip()
        full_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        return GenerationResult(new_text=new_text, full_text=full_text)

    def close(self):
        self.model = None
        self.tokenizer = None
        self.adapter_names.clear()
        self.active_adapter_path = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class OrganAgentsInference:
    def __init__(
        self,
        repository,
        runtime,
        models_dir,
        correlator_lora_path=None,
        compensator_lora_path=None,
    ):
        self.repository = repository
        self.runtime = runtime
        self.models_dir = Path(models_dir)
        self.role_paths = {
            "correlator": correlator_lora_path,
            "compensator": compensator_lora_path,
        }
        self.analyzer = RuleAnalyzer()
        self.compensation_history = CompensationHistory(maxlen=MAX_HISTORY_STEPS)

    @staticmethod
    def _validate_adapter(path):
        path = Path(path)
        has_weights = (path / "adapter_model.safetensors").is_file() or (
            path / "adapter_model.bin"
        ).is_file()
        if not (path / "adapter_config.json").is_file() or not has_weights:
            raise FileNotFoundError(f"Incomplete PEFT adapter: {path}")
        return path.resolve()

    def simulator_path(self, system_name):
        directory = ADAPTER_DIR_NAMES.get(system_name)
        if directory is None:
            raise ValueError(f"Unsupported system: {system_name}")
        return self._validate_adapter(self.models_dir / directory)

    def role_path(self, role):
        candidate = self.role_paths[role] or self.models_dir / role
        path = self._validate_adapter(candidate)
        metadata_path = path / "adapter_role.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing role metadata: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("role") != role:
            raise ValueError(
                f"Adapter role mismatch at {path}: expected {role}, found {metadata.get('role')}."
            )
        return path

    @staticmethod
    def build_correlator_prompt(context, summary, candidate_variables, target_system):
        candidates = [
            full_name
            for system_name in sorted(candidate_variables)
            for full_name in candidate_variables[system_name]
        ]
        return "\n".join(
            [
                context,
                summary,
                "<candidate>\n" + "\n".join(candidates) + "\n</candidate>",
                (
                    f"Select only candidate variables outside the {target_system} system that improve its next-state prediction. "
                    "Return exactly one <reference> block with one fully qualified variable per line. "
                    "Return an empty block when no candidate is useful."
                ),
            ]
        )

    @staticmethod
    def build_simulator_prompt(context, reference_block, system_name, variables):
        requested = "\n".join(f"{name}: (value, confidence)" for name in variables)
        return "\n".join(
            [
                context,
                reference_block,
                (
                    f"Predict the next value and confidence for every {system_name} variable. "
                    "Return exactly one <simulation> block and no text outside it."
                ),
                "<simulation>\n" + requested + "\n</simulation>",
            ]
        )

    @staticmethod
    def apply_compensation(prediction, residuals):
        adjusted = {}
        for full_name, (value, confidence) in prediction.items():
            residual = residuals.get(full_name)
            if confidence < COMPENSATION_CONFIDENCE_THRESHOLD and residual is not None:
                value += residual
            adjusted[full_name] = (value, confidence)
        return adjusted

    def run_window(
        self,
        patient_id,
        system_name,
        time_window,
        state,
        all_states,
        with_summary,
        with_reference,
        with_compensator,
        apply_compensation,
        max_new_tokens,
    ):
        context = self.repository.build_context(
            patient_id, system_name, time_window, state
        )
        end_time = extract_time_range(context)[1]
        summary = ""
        analyzer_raw_output = ""
        if with_summary:
            analyzer_prompt = ""
            summary = self.analyzer.summarize(
                patient_id, system_name, end_time, context
            )
            analyzer_raw_output = summary
        else:
            analyzer_prompt = ""

        candidate_variables = {
            other_system: sorted(other_state)
            for other_system, other_state in all_states.items()
            if other_system != system_name
        }
        correlator_prompt = ""
        correlator_raw_output = ""
        references = []
        if with_reference:
            correlator_prompt = self.build_correlator_prompt(
                context, summary, candidate_variables, system_name
            )
            correlator_generation = self.runtime.generate(
                correlator_prompt,
                self.role_path("correlator"),
                max(max_new_tokens, 512),
            )
            correlator_raw_output = correlator_generation.new_text
            variable_table = {
                name: [item.split(".", 1)[1] for item in variables]
                for name, variables in candidate_variables.items()
            }
            action = parse_reference_action(
                correlator_raw_output, system_name, variable_table
            )
            references = (
                action["references"]
                if action["is_valid"]
                else recover_reference_names(candidate_variables, correlator_raw_output)
            )
        reference_block = self.repository.reference_block(all_states, references)

        simulator_prompt = self.build_simulator_prompt(
            context, reference_block, system_name, sorted(state)
        )
        simulator_generation = self.runtime.generate(
            simulator_prompt, self.simulator_path(system_name), max_new_tokens
        )
        prediction = parse_prediction_text(simulator_generation.new_text, system_name)

        compensator_prompt = ""
        compensator_raw_output = ""
        residuals = {}
        applied_residuals = {}
        if with_compensator:
            compensator_prompt = build_compensator_prompt(
                context=context,
                patient_id=patient_id,
                system_name=system_name,
                simulation=prediction,
                compensation_history=self.compensation_history,
                confidence_threshold=COMPENSATION_CONFIDENCE_THRESHOLD,
            )
            compensator_generation = self.runtime.generate(
                compensator_prompt, self.role_path("compensator"), max_new_tokens
            )
            compensator_raw_output = compensator_generation.new_text
            residuals = parse_residual_text(compensator_raw_output, system_name)
            applied_residuals = self.compensation_history.update(
                patient_id=patient_id,
                system_name=system_name,
                simulation=prediction,
                predicted_residuals=residuals if apply_compensation else {},
                confidence_threshold=COMPENSATION_CONFIDENCE_THRESHOLD,
            )

        final_prediction = (
            self.apply_compensation(prediction, applied_residuals)
            if with_compensator and apply_compensation
            else prediction
        )
        return {
            "patient_id": patient_id,
            "system_name": system_name,
            "time_window": time_window,
            "summary": summary,
            "references": references,
            "prediction": prediction,
            "residuals": residuals,
            "applied_residuals": applied_residuals,
            "final_prediction": final_prediction,
            "analyzer_prompt": analyzer_prompt,
            "analyzer_raw_output": analyzer_raw_output,
            "correlator_prompt": correlator_prompt,
            "correlator_raw_output": correlator_raw_output,
            "simulator_prompt": simulator_prompt,
            "simulator_raw_output": simulator_generation.new_text,
            "compensator_prompt": compensator_prompt,
            "compensator_raw_output": compensator_raw_output,
        }

    def run(
        self,
        patient_id,
        max_windows=None,
        with_summary=True,
        with_reference=True,
        with_compensator=True,
        apply_compensation=True,
        max_new_tokens=256,
    ):
        self.analyzer.clear_history()
        self.compensation_history.clear()
        windows = self.repository.time_windows(patient_id)
        if max_windows is not None:
            windows = windows[:max_windows]
        first_window = windows[0]
        states = {
            system_name: self.repository.initial_state(
                patient_id, first_window, system_name
            )
            for system_name in self.repository.systems(patient_id, first_window)
        }
        results = []
        for time_window in windows:
            system_names = self.repository.systems(patient_id, time_window)
            for system_name in system_names:
                if system_name not in states:
                    states[system_name] = self.repository.initial_state(
                        patient_id, time_window, system_name
                    )
            next_states = {name: dict(values) for name, values in states.items()}
            system_results = []
            for system_name in system_names:
                system_result = self.run_window(
                    patient_id=patient_id,
                    system_name=system_name,
                    time_window=time_window,
                    state=states[system_name],
                    all_states=states,
                    with_summary=with_summary,
                    with_reference=with_reference,
                    with_compensator=with_compensator,
                    apply_compensation=apply_compensation,
                    max_new_tokens=max_new_tokens,
                )
                updated = {}
                for full_name, values in states[system_name].items():
                    predicted = system_result["final_prediction"].get(full_name)
                    next_value = predicted[0] if predicted is not None else values[-1]
                    updated[full_name] = (values + [float(next_value)])[-MAX_HISTORY_STEPS:]
                next_states[system_name] = updated
                system_results.append(system_result)
            states = next_states
            results.append({"time_window": time_window, "systems": system_results})
        return {
            "patient_id": patient_id,
            "num_windows": len(results),
            "configuration": {
                "with_summary": with_summary,
                "with_reference": with_reference,
                "with_compensator": with_compensator,
                "apply_compensation": apply_compensation,
                "compensation_confidence_threshold": COMPENSATION_CONFIDENCE_THRESHOLD,
                "max_new_tokens": max_new_tokens,
            },
            "windows": results,
        }


def remove_prompts(payload):
    if isinstance(payload, dict):
        return {
            key: remove_prompts(value)
            for key, value in payload.items()
            if not key.endswith("_prompt")
        }
    if isinstance(payload, list):
        return [remove_prompts(value) for value in payload]
    return payload
