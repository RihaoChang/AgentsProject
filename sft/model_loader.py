import os
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from sft.lora_config import LORA_CONFIG

SUPPORTED_MODELS = {
    'qwen3': "Qwen/Qwen3-8B",
}

def _resolve_model_source(model_name):
    if model_name in SUPPORTED_MODELS:
        return SUPPORTED_MODELS[model_name]
    if Path(model_name).exists() or "/" in model_name:
        return model_name
    choices = ", ".join(sorted(SUPPORTED_MODELS))
    raise ValueError(f"Unsupported model '{model_name}'. Use one of: {choices}, a local path, or a Hub id.")


def load_model_and_tokenizer(
    model_name="qwen3",
    lora=True,
    lora_weights_path=None,
    torch_dtype=None,
    device_map="auto",
    is_trainable=False,
):
    model_source = _resolve_model_source(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    tokenizer.truncation_side = 'left'

    if torch_dtype is None:
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        trust_remote_code=True,
        dtype=torch_dtype,
        device_map=device_map,
    )
    if lora_weights_path is not None:
        if not os.path.exists(lora_weights_path):
            raise FileNotFoundError(f"LoRA checkpoint not found: {lora_weights_path}")
        model = PeftModel.from_pretrained(
            model,
            lora_weights_path,
            is_trainable=is_trainable,
        )
    elif lora:
        config = LoraConfig(**LORA_CONFIG)
        model = get_peft_model(model, config)
    return model, tokenizer
