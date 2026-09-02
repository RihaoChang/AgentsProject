import math
import re
from collections import defaultdict, deque


def canonical_variable_name(system_name, variable_name):
    variable_name = str(variable_name).strip()
    return variable_name if "." in variable_name else f"{system_name}.{variable_name}"


def unpack_simulation_value(value_and_confidence):
    if isinstance(value_and_confidence, dict):
        value = value_and_confidence.get("value")
        confidence = value_and_confidence.get("conf", value_and_confidence.get("confidence"))
        return value, confidence
    if isinstance(value_and_confidence, (tuple, list)):
        value = value_and_confidence[0] if value_and_confidence else None
        confidence = value_and_confidence[1] if len(value_and_confidence) > 1 else None
        return value, confidence
    return value_and_confidence, None


def extract_residual_block(response):
    blocks = re.findall(r"<residual>(.*?)</residual>", response, flags=re.DOTALL)
    return blocks[-1].strip() if blocks else response


def parse_residual_text(text, system_name=None):
    result = {}
    for line in (line for line in text.strip().splitlines() if line.strip()):
        match = re.match(r"\s*([^:]+):\s*\(([^)]*)\)\s*$", line)
        if not match:
            continue
        variable_name, raw_value = match.group(1).strip(), match.group(2).strip()
        if system_name:
            variable_name = canonical_variable_name(system_name, variable_name)
        if raw_value.lower() == "null" or not raw_value:
            result[variable_name] = None
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            value = None
        result[variable_name] = value if value is not None and math.isfinite(value) else None
    return result


class CompensationHistory:
    def __init__(self, maxlen=6):
        self.maxlen = int(maxlen)
        self.values = defaultdict(
            lambda: defaultdict(lambda: defaultdict(lambda: deque(maxlen=self.maxlen)))
        )

    def clear(self):
        self.values.clear()

    def snapshot(self, patient_id, system_name, variable_names):
        snapshot = {}
        for variable_name in sorted(variable_names):
            full_name = canonical_variable_name(system_name, variable_name)
            history = list(self.values[patient_id][system_name][full_name])
            snapshot[full_name] = [None] * (self.maxlen - len(history)) + history
        return snapshot

    def update(self, patient_id, system_name, simulation, predicted_residuals, confidence_threshold):
        normalized_residuals = {
            canonical_variable_name(system_name, key): value
            for key, value in predicted_residuals.items()
        }
        applied = {}
        for variable_name, value_and_confidence in simulation.items():
            full_name = canonical_variable_name(system_name, variable_name)
            _, confidence = unpack_simulation_value(value_and_confidence)
            residual = normalized_residuals.get(full_name)
            try:
                residual = float(residual) if residual is not None else None
            except (TypeError, ValueError):
                residual = None
            if residual is not None and not math.isfinite(residual):
                residual = None
            try:
                confidence = float(confidence)
            except (TypeError, ValueError):
                confidence = None
            use_residual = (
                confidence is not None
                and confidence < float(confidence_threshold)
                and residual is not None
            )
            correction = residual if use_residual else None
            self.values[patient_id][system_name][full_name].append(correction)
            applied[full_name] = correction
        return applied


def build_compensator_prompt(
    context,
    patient_id,
    system_name,
    simulation,
    compensation_history,
    confidence_threshold,
):
    normalized_simulation = {
        canonical_variable_name(system_name, key): unpack_simulation_value(value)
        for key, value in simulation.items()
    }
    history = compensation_history.snapshot(
        patient_id, system_name, normalized_simulation.keys()
    )
    simulation_lines = [
        f"    {key}: ({value}, {confidence})"
        for key, (value, confidence) in sorted(normalized_simulation.items())
    ]
    history_lines = [
        f"    {key}: [{', '.join('null' if value is None else str(value) for value in values)}]"
        for key, values in sorted(history.items())
    ]
    residual_lines = [f"    {key}: (residual)" for key in sorted(normalized_simulation)]
    return "\n".join(
        [
            context.strip(),
            "<simulation>",
            *simulation_lines,
            "</simulation>",
            "<res-his>",
            *history_lines,
            "</res-his>",
            (
                "Please provide residuals for variables with uncertain simulations "
                f"(confidence < {float(confidence_threshold)}), using 'null' when no correction is applicable."
            ),
            "<residual>",
            *residual_lines,
            "</residual>",
        ]
    )
