import json
from pathlib import Path

from peft import PeftModel
from transformers import Trainer, TrainingArguments

from sft.dataset import LoraPromptDataset, Stage1DataCollator
from sft.model_loader import load_model_and_tokenizer
from sft.stage1_loss import (
    attach_auxiliary_heads,
    compute_auxiliary_losses,
    load_auxiliary_heads,
    save_auxiliary_heads,
)


class Stage1Trainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        value_positions = inputs.pop("value_positions")
        confidence_positions = inputs.pop("confidence_positions")
        value_targets = inputs.pop("value_targets")
        field_mask = inputs.pop("field_mask")
        outputs = model(
            **inputs,
            output_hidden_states=True,
            use_cache=False,
        )
        sft_loss = outputs.loss
        constraint_loss, value_loss, conf_loss = compute_auxiliary_losses(
            model=model,
            hidden_states=outputs.hidden_states[-1],
            value_positions=value_positions,
            confidence_positions=confidence_positions,
            value_targets=value_targets,
            field_mask=field_mask,
            confidence_weight=self.confidence_weight,
        )
        total_loss = sft_loss + constraint_loss
        
        if hasattr(self, 'log') and self.state is not None and self.state.global_step % 10 == 0:
            log_dict = {
                "sft_loss": sft_loss.item(),
                "value_loss": value_loss.item(),
                "conf_loss": conf_loss.item(),
                "constraint_loss": constraint_loss.item(),
                "total_loss": total_loss.item(),
            }
            self.log(log_dict)
        return (total_loss, outputs) if return_outputs else total_loss

    def _save(self, output_dir=None, state_dict=None):
        super()._save(output_dir=output_dir, state_dict=state_dict)
        save_auxiliary_heads(self.model, output_dir or self.args.output_dir)

def finetune_stage1(
    model_name='qwen3',
    lora=True,
    system_name=None,
    data_path="data/processed/lora_train.jsonl",
    baseinfo_path="data/processed/baseinfo.json",
    treatment_path="data/processed/treatment.json",
    physio_ranges_path="data/processed/physio_ranges.json",
    output_dir='',
    batch_size=4,
    epochs=3,
    lr=2e-5,
    logging_steps=50,
    save_steps=200,
    eval_steps=200,
    save_total_limit=2,
    fp16=True,
    max_grad_norm=1.0,
    warmup_ratio=0.03,
    confidence_weight=0.5,
    max_length=1024,
    resume_from_checkpoint=None,
):
    with open(physio_ranges_path, 'r', encoding='utf-8') as f:
        physio_ranges = json.load(f)

    model, tokenizer = load_model_and_tokenizer(
        model_name,
        lora=lora,
        lora_weights_path=resume_from_checkpoint if lora else None,
        device_map=None,
        is_trainable=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    attach_auxiliary_heads(model)
    if resume_from_checkpoint:
        load_auxiliary_heads(model, resume_from_checkpoint)
    dataset = LoraPromptDataset(
        data_path,
        tokenizer,
        system_name=system_name,
        baseinfo_path=baseinfo_path,
        treatment_path=treatment_path,
        physio_ranges=physio_ranges,
        max_length=max_length,
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        num_train_epochs=epochs,
        learning_rate=lr,
        save_steps=save_steps,
        eval_steps=eval_steps,
        logging_steps=logging_steps,
        save_total_limit=save_total_limit,
        fp16=fp16,
        logging_dir=str(Path(output_dir) / "tensorboard"),
        report_to="tensorboard", 
        max_grad_norm=max_grad_norm,
        warmup_ratio=warmup_ratio,
        remove_unused_columns=False,
    )

    trainer = Stage1Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=None,
        processing_class=tokenizer,   
        data_collator=Stage1DataCollator(),
    )
    trainer.confidence_weight = confidence_weight
    
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    
    if isinstance(trainer.model, PeftModel):
        trainer.model.save_pretrained(output_dir)
        save_auxiliary_heads(trainer.model, output_dir)
        print(f"Only save LoRA adapter weights at: {output_dir}")
    else:
        trainer.save_model(output_dir)
        print(f"Save complete model weights to: {output_dir}")
    print(f"Stage I finished, saved at: {output_dir}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='qwen3', help='Base LLM')
    parser.add_argument('--lora', action='store_true', help='lora')
    parser.add_argument('--system_name', type=str, default=None, help='system for finetuning')
    parser.add_argument('--data_path', type=str, default='data/processed/lora_train.jsonl')
    parser.add_argument('--physio_ranges_path', type=str, default='data/processed/physio_ranges.json')
    parser.add_argument('--baseinfo_path', type=str, default='data/processed/baseinfo.json')
    parser.add_argument('--treatment_path', type=str, default='data/processed/treatment.json')
    parser.add_argument('--output_dir', type=str, default='llm/Stage1_ckpt/lora_stage1')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--logging_steps', type=int, default=50)
    parser.add_argument('--save_steps', type=int, default=200)
    parser.add_argument('--eval_steps', type=int, default=200)
    parser.add_argument('--save_total_limit', type=int, default=2)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--warmup_ratio', type=float, default=0.03)
    parser.add_argument('--confidence_weight', type=float, default=0.5)
    parser.add_argument('--max_length', type=int, default=1024)
    parser.add_argument('--resume_from_checkpoint', type=str, default=None)
    args = parser.parse_args()
    finetune_stage1(
        model_name=args.model_name,
        lora=args.lora,
        system_name=args.system_name,
        data_path=args.data_path,
        baseinfo_path=args.baseinfo_path,
        treatment_path=args.treatment_path,
        physio_ranges_path=args.physio_ranges_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        save_total_limit=args.save_total_limit,
        fp16=args.fp16,
        max_grad_norm=args.max_grad_norm,
        warmup_ratio=args.warmup_ratio,
        confidence_weight=args.confidence_weight,
        max_length=args.max_length,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
