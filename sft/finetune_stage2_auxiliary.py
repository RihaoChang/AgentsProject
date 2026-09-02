import argparse
import json
from pathlib import Path

from transformers import Trainer, TrainingArguments, default_data_collator

from sft.auxiliary_schema import validate_auxiliary_training_item
from sft.dataset import PromptResponseDataset
from sft.model_loader import load_model_and_tokenizer


def train(args):
    model, tokenizer = load_model_and_tokenizer(
        "qwen3", lora=True, device_map=None
    )
    dataset = PromptResponseDataset(
        args.data_path,
        tokenizer,
        max_length=args.max_length,
        max_response_length=args.max_response_length,
    )
    for index, sample in enumerate(dataset.samples):
        validate_auxiliary_training_item(sample, args.agent, index=index)
    output_dir = args.output_dir or f"llm/Stage2_ckpt/{args.agent}"
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=0.03,
        max_grad_norm=1.0,
        fp16=args.fp16,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="tensorboard",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=default_data_collator,
        processing_class=tokenizer,
    )
    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    Path(output_dir, "adapter_role.json").write_text(
        json.dumps(
            {
                "role": args.agent,
                "training_objective": "teacher_forced_token_cross_entropy",
                "structured_response_tag": (
                    "summary" if args.agent == "analyzer" else "residual"
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Analyzer or Compensator adapter.")
    parser.add_argument("--agent", choices=("analyzer", "compensator"), required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-response-length", type=int, default=512)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
