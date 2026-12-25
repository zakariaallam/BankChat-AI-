import pandas as pd
from datasets import load_dataset

from bankchat_ai.config import DATA_PATH


def load_data(dataset_id: str, cache_data: bool) -> pd.DataFrame:
    target_file = DATA_PATH / "raw" / "bitext.csv"

    if target_file.is_file():
        return pd.read_csv(target_file)

    df = load_dataset(dataset_id)["train"].to_pandas()
    if cache_data:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target_file, index=False)
    return df


def clean_rows(rows, config):
    columns = [config[key + "_column"] for key in ("instruction", "response", "category", "intent")]
    text = rows[columns].astype("string").apply(lambda col: col.str.strip())
    missing = text.isna() | text.eq("")
    valid = text.loc[~missing.any(axis=1)]
    short = valid[columns[1]].str.split().str.len() < config["min_response_words"]
    valid = valid.loc[~short]
    duplicate = valid[columns[0]].str.casefold().duplicated()
    cleaned = valid.loc[~duplicate].reset_index(drop=True)
    return cleaned, {
        "input": len(rows),
        "missing_or_empty": missing.sum().to_dict(),
        "short_answers": int(short.sum()),
        "duplicate_questions": int(duplicate.sum()),
        "retained": len(cleaned),
        "categories": cleaned[columns[2]].value_counts().to_dict(),
        "intents": cleaned[columns[3]].value_counts().to_dict(),
    }


def main():
    import json

    from bankchat_ai.config import CONFIGS_PATH, ROOT
    from bankchat_ai.data.preparation import save_jsonl, split_dataset
    from bankchat_ai.models.loader import tokenizer_auto, training_max_length
    from bankchat_ai.utils import load_yaml_config, row_to_messages

    config = load_yaml_config(CONFIGS_PATH / "dataset_config.yaml")
    model = load_yaml_config(CONFIGS_PATH / "qlora_config.yaml")["model_name"]
    rows, report = clean_rows(load_data(config["dataset_name"], True), config)
    tokenizer = tokenizer_auto(model)
    system = config["system_prompt"]
    limit = training_max_length(tokenizer, system, config["max_seq_length"])
    report.update(model=model, effective_max_length=limit)
    for name, split in zip(("train", "val", "test"), split_dataset(rows, config)):
        records = []
        lengths = []
        for question, answer in zip(split[config["instruction_column"]], split[config["response_column"]]):
            turns = row_to_messages({"instruction": question, "response": answer}, system)
            records.append({"messages": turns})
        for start in range(0, len(records), 128):
            batch = [row["messages"] for row in records[start:start + 128]]
            ids = tokenizer.apply_chat_template(batch, tokenize=True, return_dict=False)
            lengths.extend(map(len, ids))
        sizes = pd.Series(lengths)
        report[name] = {
            "count": len(records),
            "token_quantiles": sizes.quantile([0.5, 0.95, 0.99, 1]).to_dict(),
            "over_limit": int((sizes > limit).sum()),
        }
        save_jsonl(records, ROOT / config[name + "_file"])
    path = ROOT / config["output_dir"] / "analysis.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
