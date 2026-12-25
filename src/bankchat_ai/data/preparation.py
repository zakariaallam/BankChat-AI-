import json
from pathlib import Path

from datasets import Dataset
from sklearn.model_selection import train_test_split

from bankchat_ai.config import DATA_PATH, ROOT
from bankchat_ai.data.prepare_dataset import clean_rows, load_data
from bankchat_ai.utils import convert_to_message


def split_dataset(rows, data_config):
    """Return the notebook's deterministic train, validation, and test splits."""
    intent = data_config["intent_column"]
    seed = data_config["seed"]
    test_ratio = data_config["test_ratio"]
    train_val, test = train_test_split(
        rows, test_size=test_ratio, random_state=seed, stratify=rows[intent]
    )
    train, validation = train_test_split(
        train_val,
        test_size=data_config["val_ratio"] / (1 - test_ratio),
        random_state=seed,
        stratify=train_val[intent],
    )
    return train, validation, test


def save_jsonl(data, filename: str | Path) -> None:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for example in data:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")


def _load_splits(paths, data_config):
    train_path = ROOT / paths["train_file"]
    val_path = ROOT / paths["val_file"]
    if not train_path.exists() and not val_path.exists():
        # Older exports from preparation.ipynb used data/jsonl.
        train_path = DATA_PATH / "jsonl" / "train.jsonl"
        val_path = DATA_PATH / "jsonl" / "val.jsonl"
    if train_path.is_file() and val_path.is_file():
        def read_jsonl(path):
            with path.open(encoding="utf-8-sig") as file:
                return Dataset.from_list([json.loads(line) for line in file if line.strip()])

        return read_jsonl(train_path), read_jsonl(val_path)
    if train_path.exists() or val_path.exists():
        raise FileNotFoundError(f"Expected both prepared splits: {train_path} and {val_path}")

    print("Prepared JSONL files are absent. Splitting the Bitext dataset.")
    rows = load_data(data_config["dataset_name"], cache_data=False)
    rows, _ = clean_rows(rows, data_config)
    train, validation, _ = split_dataset(rows, data_config)
    columns = [data_config["instruction_column"], data_config["response_column"]]
    return (
        Dataset.from_pandas(train[columns], preserve_index=False),
        Dataset.from_pandas(validation[columns], preserve_index=False),
    )


def _format_split(dataset, name, data_config, max_samples):
    if not len(dataset):
        raise ValueError(f"The {name} split is empty.")
    if max_samples is not None:
        dataset = dataset.shuffle(seed=data_config["seed"])
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    system = {"role": "system", "content": data_config["system_prompt"]}
    instruction = data_config["instruction_column"]
    response = data_config["response_column"]

    def format_row(row, index):
        messages = row.get("messages") or row.get("message")
        if messages is None:
            raw = {"instruction": row[instruction], "response": row[response]}
            messages = convert_to_message(raw, system["content"])["message"]
        turns = messages[1:] if messages and messages[0]["role"] == "system" else messages
        if [message["role"] for message in turns] != ["user", "assistant"] or any(
            not isinstance(message["content"], str) or not message["content"].strip()
            for message in turns
        ):
            raise ValueError(
                f"Expected a user question and an assistant answer in {name} row {index}."
            )

        return {"prompt": [system, turns[0]], "completion": turns[1:]}

    return dataset.map(
        format_row,
        with_indices=True,
        remove_columns=dataset.column_names,
        desc=f"Formatting {name}",
    )


def load_sft_datasets(paths, data_config, max_samples: int | None = None):
    """Load train and validation data for completion-only SFT."""
    train, validation = _load_splits(paths, data_config)
    return (
        _format_split(train, "train", data_config, max_samples),
        _format_split(validation, "validation", data_config, max_samples),
    )
