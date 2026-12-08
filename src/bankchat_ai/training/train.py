import argparse
import json

from bankchat_ai.config import CONFIGS_PATH, ROOT
from bankchat_ai.utils import convert_to_message, load_yaml_config


def _load_splits(paths, data_config):
    from datasets import Dataset

    train_path = ROOT / paths["train_file"]
    val_path = ROOT / paths["val_file"]
    if train_path.is_file() and val_path.is_file():
        def read_jsonl(path):
            with path.open(encoding="utf-8-sig") as file:
                return Dataset.from_list([json.loads(line) for line in file if line.strip()])

        return read_jsonl(train_path), read_jsonl(val_path)
    if train_path.exists() or val_path.exists():
        raise FileNotFoundError(f"Expected both prepared splits: {train_path} and {val_path}")

    from sklearn.model_selection import train_test_split

    from bankchat_ai.data.prepare_dataset import load_data

    print("Prepared JSONL files are absent. Splitting the Bitext data by intent.")
    instruction = data_config["instruction_column"]
    response = data_config["response_column"]
    intent = data_config["intent_column"]
    columns = [instruction, response, intent]
    rows = load_data(data_config["dataset_name"], cache_data=False)
    rows = rows[columns].dropna()
    for column in columns:
        rows[column] = rows[column].str.strip()
    rows = rows[(rows[columns] != "").all(axis=1)].drop_duplicates([instruction, response])

    seed = data_config["seed"]
    train_val, _ = train_test_split(
        rows, test_size=data_config["test_ratio"], random_state=seed, stratify=rows[intent]
    )
    train_val_fraction = data_config["train_ratio"] + data_config["val_ratio"]
    val_fraction = data_config["val_ratio"] / train_val_fraction
    train_rows, val_rows = train_test_split(
        train_val, test_size=val_fraction, random_state=seed, stratify=train_val[intent]
    )
    return (
        Dataset.from_pandas(train_rows, preserve_index=False),
        Dataset.from_pandas(val_rows, preserve_index=False),
    )


def _format_split(dataset, name, data_config, max_samples):
    if not len(dataset):
        raise ValueError(f"The {name} split is empty.")
    if max_samples is not None:
        dataset = dataset.shuffle(seed=data_config["seed"])
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    system = {"role": "system", "content": data_config["system_prompt"]}

    def format_row(row, index):
        messages = row.get("messages") or row.get("message")
        if messages is None:
            raw = {
                "instruction": row[data_config["instruction_column"]],
                "response": row[data_config["response_column"]],
            }
            messages = convert_to_message(raw, system["content"])["message"]
        if messages and messages[0]["role"] == "system":
            messages = messages[1:]
        if [message["role"] for message in messages] != ["user", "assistant"] or any(
            not isinstance(message["content"], str) or not message["content"].strip()
            for message in messages
        ):
            raise ValueError(
                f"Expected a user question and an assistant answer in {name} row {index}."
            )

        return {"prompt": [system, messages[0]], "completion": [messages[1]]}

    return dataset.map(
        format_row,
        with_indices=True,
        remove_columns=dataset.column_names,
        desc=f"Formatting {name}",
    )


def train(max_samples: int | None = None) -> None:
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be greater than zero.")

    import torch
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    data_config = load_yaml_config(CONFIGS_PATH / "dataset_config.yaml")
    qlora_config = load_yaml_config(CONFIGS_PATH / "qlora_config.yaml")
    training_options = qlora_config["training"].copy()
    quantization = qlora_config["quantization"]
    use_4bit = quantization["load_in_4bit"]
    uses_paged_optimizer = training_options.get("optim") == "paged_adamw_8bit"
    if use_4bit and uses_paged_optimizer and not torch.cuda.is_available():
        raise RuntimeError(
            "The configured QLoRA optimizer requires CUDA. Run with CUDA-enabled PyTorch on a GPU."
        )

    output_dir = ROOT / training_options["output_dir"]
    adapter_dir = ROOT / qlora_config["paths"]["adapter_dir"]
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

    train_split, val_split = _load_splits(qlora_config["paths"], data_config)
    train_dataset = _format_split(train_split, "train", data_config, max_samples)
    val_dataset = _format_split(val_split, "validation", data_config, max_samples)
    print(f"Training samples: {len(train_dataset)} | Validation samples: {len(val_dataset)}")

    model_name = qlora_config["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_length = data_config["max_seq_length"]
    system_ids = tokenizer.apply_chat_template(
        [{"role": "system", "content": data_config["system_prompt"]}],
        tokenize=True,
        return_dict=False,
    )
    system_tokens = len(system_ids)
    if system_tokens >= max_length:
        # Keep the system prompt and reserve the configured budget for the exchange.
        max_length += system_tokens
        print(f"Using max_length={max_length} to include the {system_tokens}-token system prompt.")

    args = SFTConfig(**training_options, max_length=max_length, completion_only_loss=True)
    set_seed(args.seed)
    model_options = {}
    if use_4bit:
        model_options.update(
            quantization_config=BitsAndBytesConfig(**quantization),
            device_map={"": args.device},
        )
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_options)
    model.config.pad_token_id = tokenizer.pad_token_id
    if use_4bit:
        # The trainer manages gradient checkpointing through SFTConfig.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(**qlora_config["lora"]),
    )
    if trainer.is_world_process_zero():
        trainer.model.print_trainable_parameters()
    trainer.train()
    if args.eval_strategy == "steps":
        trainer.evaluate()

    trainer.save_model(str(adapter_dir))
    trainer.save_state()
    if trainer.is_world_process_zero():
        print(f"Adapter and tokenizer saved to {adapter_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the BankChat AI adapter with SFTTrainer.")
    parser.add_argument(
        "--max_samples", "--max-samples",
        type=int,
        metavar="N",
        help="Run one quick epoch with at most N examples per split.",
    )
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("max_samples must be greater than zero.")
    train(args.max_samples)


if __name__ == "__main__":
    main()
