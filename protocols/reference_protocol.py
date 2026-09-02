import re

EMPTY_REFERENCE_BLOCK = "<reference>\n</reference>"


def parse_reference_action(response, target_system, all_variable_set):
    matches = list(
        re.finditer(r"<reference>(.*?)</reference>", response, flags=re.DOTALL)
    )
    errors = []
    if len(matches) != 1:
        return {
            "reference_block": EMPTY_REFERENCE_BLOCK,
            "references": [],
            "is_valid": False,
            "errors": ["expected_exactly_one_complete_reference_block"],
        }

    match = matches[0]
    if response[:match.start()].strip() or response[match.end():].strip():
        errors.append("text_outside_reference_block")

    requested = [
        line.strip() for line in match.group(1).splitlines() if line.strip()
    ]
    candidates = [
        f"{system}.{variable}"
        for system, variables in all_variable_set.items()
        if system != target_system
        for variable in variables
    ]
    candidate_order = {name: index for index, name in enumerate(candidates)}
    references = []
    seen = set()
    for item in requested:
        if item not in candidate_order:
            errors.append(f"invalid_reference:{item}")
            continue
        if item in seen:
            errors.append(f"duplicate_reference:{item}")
            continue
        seen.add(item)
        references.append(item)

    references.sort(key=candidate_order.__getitem__)
    if errors:
        references = []
    return {
        "reference_block": (
            "<reference>\n" + "\n".join(references) + "\n</reference>"
        ),
        "references": references,
        "is_valid": not errors,
        "errors": errors,
    }
