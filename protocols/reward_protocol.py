import math


def compute_range_normalized_value_mse(
    prediction,
    ground_truth,
    physiological_ranges,
    missing_penalty=100.0,
):
    squared_errors = []
    for variable_name, target_value_and_confidence in ground_truth.items():
        lookup_key = variable_name
        if lookup_key not in physiological_ranges and "." in lookup_key:
            lookup_key = lookup_key.split(".", 1)[1].strip()
        if lookup_key not in physiological_ranges:
            raise KeyError(
                f"No normalization range is configured for {variable_name!r}."
            )

        bounds = physiological_ranges[lookup_key]
        minimum = float(bounds["min"])
        maximum = float(bounds["max"])
        value_range = maximum - minimum
        if not math.isfinite(value_range) or value_range <= 0:
            raise ValueError(
                f"Invalid normalization range for {variable_name!r}: {bounds!r}."
            )

        try:
            target_value = float(target_value_and_confidence[0])
            predicted_value = float(prediction[variable_name][0])
            valid = math.isfinite(target_value) and math.isfinite(predicted_value)
        except (KeyError, IndexError, TypeError, ValueError):
            valid = False

        if not valid:
            squared_errors.append(float(missing_penalty))
            continue

        normalized_target = 10.0 * (target_value - minimum) / value_range
        normalized_prediction = 10.0 * (predicted_value - minimum) / value_range
        squared_errors.append((normalized_prediction - normalized_target) ** 2)

    if not squared_errors:
        raise ValueError("The ground-truth block contains no scoreable variables.")
    return sum(squared_errors) / len(squared_errors)
