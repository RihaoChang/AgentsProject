import argparse
import json
import sys
from pathlib import Path

from demo.runtime import (
    InferenceRepository,
    OrganAgentsInference,
    SerialModelRuntime,
    remove_prompts,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run Organ-Agents inference.")
    parser.add_argument("--records-path", required=True)
    parser.add_argument("--baseinfo-path", required=True)
    parser.add_argument("--treatment-path", required=True)
    parser.add_argument("--patient-id")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--cache-dir")
    parser.add_argument("--correlator-lora-path")
    parser.add_argument("--compensator-lora-path")
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--no-summary", action="store_true")
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--no-compensator", action="store_true")
    parser.add_argument("--no-apply-compensation", action="store_true")
    parser.add_argument("--include-prompts", action="store_true")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    repository = InferenceRepository(
        records_path=args.records_path,
        baseinfo_path=args.baseinfo_path,
        treatment_path=args.treatment_path,
    )
    patient_ids = repository.patient_ids()
    patient_id = args.patient_id
    if patient_id is None:
        if len(patient_ids) != 1:
            raise ValueError("--patient-id is required when records contain multiple patients.")
        patient_id = patient_ids[0]
    runtime = SerialModelRuntime(args.base_model, cache_dir=args.cache_dir)
    inference = OrganAgentsInference(
        repository=repository,
        runtime=runtime,
        models_dir=args.models_dir,
        correlator_lora_path=args.correlator_lora_path,
        compensator_lora_path=args.compensator_lora_path,
    )
    try:
        result = inference.run(
            patient_id=patient_id,
            max_windows=args.max_windows,
            with_summary=not args.no_summary,
            with_reference=not args.no_reference,
            with_compensator=not args.no_compensator,
            apply_compensation=not args.no_apply_compensation,
            max_new_tokens=args.max_new_tokens,
        )
    finally:
        runtime.close()
    if not args.include_prompts:
        result = remove_prompts(result)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
