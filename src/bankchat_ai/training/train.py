import argparse

from bankchat_ai.config import CONFIGS_PATH, ROOT
from bankchat_ai.utils import load_yaml_config


def train(max_samples: int | None = None, learning_rate: float | None = None) -> None:
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be greater than zero.")

    import torch
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    from bankchat_ai.data.preparation import load_sft_datasets
    from bankchat_ai.models.loader import load_model_and_tokenizer, training_max_length
    from bankchat_ai.models.lora_setup import setup_lora

    config_path = CONFIGS_PATH / "qlora_config.yaml"
    data_config = load_yaml_config(CONFIGS_PATH / "dataset_config.yaml")
    qlora_config = load_yaml_config(config_path)
    training_options = qlora_config["training"].copy()
    if training_options.get("optim") == "paged_adamw_8bit" and not torch.cuda.is_available():
        raise RuntimeError(
            "The configured QLoRA optimizer requires CUDA. Run with CUDA-enabled PyTorch on a GPU."
        )

    output_dir = ROOT / training_options["output_dir"]
    adapter_dir = ROOT / qlora_config["paths"]["adapter_dir"]
    if learning_rate is not None:
        if not 0 < learning_rate < 1:
            raise ValueError("Learning rate must be between zero and one.")
        training_options["learning_rate"] = learning_rate
        output_dir /= f"lr-{learning_rate}"
        adapter_dir /= f"lr-{learning_rate}"
    if max_samples is not None:
        output_dir /= "smoke"
        adapter_dir /= "smoke"
        training_options.update(
            num_train_epochs=min(training_options["num_train_epochs"], 1),
            logging_steps=1,
            eval_strategy="epoch",
            save_strategy="no",
            warmup_steps=0,
        )
    training_options["output_dir"] = str(output_dir)
    # Transformers 5 accepts the warmup fraction through warmup_steps.
    training_options.setdefault("warmup_steps", training_options.pop("warmup_ratio", 0))
    training_options.setdefault("report_to", "none")
    training_options.setdefault("logging_first_step", True)

    train_dataset, val_dataset = load_sft_datasets(qlora_config["paths"], data_config, max_samples)
    print(f"Training samples: {len(train_dataset)} | Validation samples: {len(val_dataset)}")

    set_seed(training_options["seed"])
    model, tokenizer = load_model_and_tokenizer(config_path)
    model = setup_lora(model, config_path, use_gradient_checkpointing=False)
    max_length = training_max_length(
        tokenizer, data_config["system_prompt"], data_config["max_seq_length"]
    )

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**training_options, max_length=max_length, completion_only_loss=True),
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )
    if trainer.is_world_process_zero():
        trainer.model.print_trainable_parameters()
    trainer.train()
    if trainer.args.eval_strategy == "steps":
        trainer.evaluate()

    trainer.save_model(str(adapter_dir))
    trainer.save_state()
    if trainer.is_world_process_zero():
        from bankchat_ai.training.loss import save_curves

        (output_dir / "training_config.json").write_text(trainer.args.to_json_string(), encoding="utf-8")
        tokenizer.save_pretrained(str(adapter_dir))
        save_curves(trainer.state.log_history, output_dir)
        print(f"Adapter and tokenizer saved to {adapter_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the BankChat AI adapter with SFTTrainer.")
    parser.add_argument(
        "--max_samples", "--max-samples",
        type=int,
        metavar="N",
        help="Run one quick epoch with at most N examples per split.",
    )
    parser.add_argument("--learning-rate", type=float)
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("max_samples must be greater than zero.")
    train(args.max_samples, args.learning_rate)
