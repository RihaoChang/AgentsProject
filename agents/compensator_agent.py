import torch

from protocols.compensation_protocol import (
    CompensationHistory,
    build_compensator_prompt,
    canonical_variable_name,
    extract_residual_block,
    parse_residual_text,
    unpack_simulation_value,
)
from sft.model_loader import load_model_and_tokenizer


class CompensatorAgent:
    def __init__(self, config, system_name, lora_path, eval=True, max_residual_history=6, confidence_threshold=0.7):
        self.config = config
        self.model, self.tokenizer = load_model_and_tokenizer(
            model_name='qwen3',
            lora=True,
            lora_weights_path=lora_path,
            is_trainable=not eval,
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if eval:
            self.model.eval()
        else:
            self.model.train()
        self.system_name = system_name
        self.confidence_threshold = float(confidence_threshold)

        self.compensation_history = CompensationHistory(maxlen=max_residual_history)
        self.max_residual_history = max_residual_history

    def predict(self, input_data_list, max_new_tokens=256):
        prompts = []
        for sample in input_data_list:
            prompt = self.format_prompt(
                patient_id=sample['patient_id'],
                time_window=sample['time_window'],
                history=sample.get('history', {}),
                simulation=sample.get('simulation', {}),
            )
            prompts.append(prompt)

        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )

        sequences = outputs if isinstance(outputs, torch.Tensor) else outputs[0]
        input_length = inputs["input_ids"].shape[1]
        generated_sequences = sequences[:, input_length:]
        responses = self.tokenizer.batch_decode(generated_sequences, skip_special_tokens=True)
        return [self.extract_residual_block(resp) for resp in responses]
        
    def format_prompt(self, patient_id, time_window, history, simulation):
        sys_name = self.system_name
        history_lines = []
        for k, arr in history.items():
            full = canonical_variable_name(sys_name, k)
            arr_str = ", ".join([str(x) for x in arr])
            history_lines.append(f"    {full}: [{arr_str}]")
        context = "\n".join(
            [f"<system={sys_name}>", f"<ICU Time={time_window}>", *history_lines]
        )
        return build_compensator_prompt(
            context=context,
            patient_id=patient_id,
            system_name=sys_name,
            simulation=simulation,
            compensation_history=self.compensation_history,
            confidence_threshold=self.confidence_threshold,
        )

    def extract_residual_block(self, response: str) -> str:
        return extract_residual_block(response)

    def parse_residual_text(self, text: str) -> dict:
        return parse_residual_text(text, system_name=self.system_name)

    def postprocess_and_update_history(self, patient_id: str, residual_map: dict, simulation: dict) -> dict:
        return self.compensation_history.update(
            patient_id=patient_id,
            system_name=self.system_name,
            simulation=simulation,
            predicted_residuals=residual_map,
            confidence_threshold=self.confidence_threshold,
        )

    def clear_history(self):
        self.compensation_history.clear()

    def apply_compensation(self, simulation: dict, residuals: dict) -> dict:
        result = {}
        for var, sim_val in simulation.items():
            yhat, _ = unpack_simulation_value(sim_val)
            yhat = float(yhat)
            full_name = canonical_variable_name(self.system_name, var)
            ehat = residuals.get(full_name, residuals.get(var))
            result[var] = yhat if ehat is None else yhat + float(ehat)
        return result
