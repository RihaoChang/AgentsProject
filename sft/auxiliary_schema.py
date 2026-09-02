from protocols.compensation_protocol import (
    build_compensator_prompt,
    canonical_variable_name,
)

COMPENSATION_HISTORY_SOURCE = "past_model_predicted_corrections"
TARGET_RESIDUAL_SOURCE = "current_observation_minus_simulation"


def build_compensator_training_item(
    context,
    patient_id,
    system_name,
    simulation,
    compensation_history,
    target_residuals,
    confidence_threshold=0.7,
):
    prompt = build_compensator_prompt(
        context=context,
        patient_id=patient_id,
        system_name=system_name,
        simulation=simulation,
        compensation_history=compensation_history,
        confidence_threshold=confidence_threshold,
    )
    normalized_targets = {
        canonical_variable_name(system_name, key): value
        for key, value in target_residuals.items()
    }
    response_lines = []
    for variable_name in sorted(
        canonical_variable_name(system_name, key) for key in simulation
    ):
        value = normalized_targets.get(variable_name)
        response_lines.append(
            f"    {variable_name}: ({'null' if value is None else float(value)})"
        )
    item = {
        "prompt": prompt,
        "response": "\n".join(["<residual>", *response_lines, "</residual>"]),
        "metadata": {
            "patient_id": patient_id,
            "system_name": system_name,
            "compensation_history_source": COMPENSATION_HISTORY_SOURCE,
            "target_residual_source": TARGET_RESIDUAL_SOURCE,
            "confidence_threshold": float(confidence_threshold),
        },
    }
    validate_auxiliary_training_item(item, "compensator")
    return item


def validate_auxiliary_training_item(item, agent, index=None):
    location = f"row {index}" if index is not None else "training row"
    if "prompt" not in item or "response" not in item:
        raise ValueError(f"{location} must contain prompt and response fields.")

    prompt = item["prompt"]
    response = item["response"]
    if agent == "analyzer":
        if "<summary>" not in response or "</summary>" not in response:
            raise ValueError(f"{location} must contain one complete <summary> response.")
        return

    for opening, closing in (
        ("<simulation>", "</simulation>"),
        ("<res-his>", "</res-his>"),
    ):
        if opening not in prompt or closing not in prompt:
            raise ValueError(
                f"{location} Compensator prompt must contain both {opening} and {closing}."
            )
    if "<residual>" not in response or "</residual>" not in response:
        raise ValueError(f"{location} must contain one complete <residual> response.")

    forbidden_prompt_markers = (
        "<ground_truth>",
        "<target_residual>",
        "<observed_residual>",
        "<true_residual>",
    )
    present = [marker for marker in forbidden_prompt_markers if marker in prompt]
    if present:
        raise ValueError(
            f"{location} leaks supervision into the Compensator prompt: {present}."
        )

    metadata = item.get("metadata", {})
    if metadata.get("compensation_history_source") != COMPENSATION_HISTORY_SOURCE:
        raise ValueError(
            f"{location} must declare compensation_history_source="
            f"{COMPENSATION_HISTORY_SOURCE!r}."
        )
    if metadata.get("target_residual_source") != TARGET_RESIDUAL_SOURCE:
        raise ValueError(
            f"{location} must declare target_residual_source="
            f"{TARGET_RESIDUAL_SOURCE!r}."
        )
