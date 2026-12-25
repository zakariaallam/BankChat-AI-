import argparse
import csv
import json
from collections import Counter
from itertools import islice
from statistics import mean

from bankchat_ai.config import CONFIGS_PATH, ROOT
from bankchat_ai.inference.predict import generate_response, load_model
from bankchat_ai.utils import load_yaml_config

OUTPUT = ROOT / "outputs"


def token_f1(prediction, reference):
    predicted = prediction.casefold().split()
    expected = reference.casefold().split()
    overlap = (Counter(predicted) & Counter(expected)).total()
    return 2 * overlap / (len(predicted) + len(expected)) if overlap else 0.0


def average_length(results):
    return mean(len(item["answer"].split()) for item in results) if results else 0.0


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def questions(dataset, limit):
    for row in islice(read_rows(ROOT / dataset["test_file"]), limit):
        messages = row.get("messages") or row.get("message") or []
        if [m["role"] for m in messages] != ["system", "user", "assistant"]:
            raise ValueError("Expected system, user and assistant turns in test JSONL.")
        yield {"question": messages[1]["content"], "reference": messages[2]["content"]}


def generate(mode, config, dataset, limit):
    examples = list(questions(dataset, limit))
    if not examples:
        raise ValueError("Empty test split.")
    paths = config["paths"]
    if mode == "merged":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        directory = ROOT / paths["merged_dir"]
        model = AutoModelForCausalLM.from_pretrained(directory, dtype="bfloat16", device_map="auto")
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(directory)
    else:
        adapter = ROOT / paths["adapter_dir"] if mode == "finetuned" else None
        model, tokenizer = load_model(adapter_path=adapter)
    path = OUTPUT / f"{mode}_responses.jsonl"
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for item in examples:
            prompt = [
                {"role": "system", "content": dataset["system_prompt"]},
                {"role": "user", "content": item["question"]},
            ]
            answer = generate_response(model, tokenizer, prompt, config["evaluation"]["max_new_tokens"])
            stream.write(json.dumps({**item, "answer": answer}, ensure_ascii=False) + "\n")
    temp.replace(path)
    print(path)


def compare(candidate, review_count):
    modes = ["finetuned" if candidate == "merged" else "baseline", candidate]
    runs = [list(read_rows(OUTPUT / f"{mode}_responses.jsonl")) for mode in modes]
    pairs = list(zip(*runs, strict=True))
    if not pairs or any(
        left[key] != right[key] for left, right in pairs for key in ("question", "reference")
    ):
        raise ValueError("Run both models on the same nonempty test split in the same order.")
    prefix = "merge_check" if candidate == "merged" else "comparison"
    report = [
        f"# Comparaison sur {len(pairs)} questions",
        "",
        "| Modèle | Non vides | Token F1 | Longueur moyenne (mots) |",
        "|---|---:|---:|---:|",
    ]
    for mode, rows in zip(modes, runs):
        rate = mean(bool(r["answer"].strip()) for r in rows)
        score = mean(token_f1(r["answer"], r["reference"]) for r in rows)
        report.append(f"| {mode} | {rate:.1%} | {score:.4f} | {average_length(rows):.1f} |")
    identical = sum(a["answer"] == b["answer"] for a, b in pairs)
    report.extend(["", f"Réponses identiques entre modèles — {identical}/{len(pairs)}"])
    path = OUTPUT / f"{prefix}.md"
    path.write_text("\n".join(report) + "\n", encoding="utf-8")
    with (OUTPUT / f"{prefix}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["question", "reference", *modes, "review", "notes"])
        for index, (left, right) in enumerate(pairs):
            writer.writerow([left["question"], left["reference"], left["answer"], right["answer"],
                             "yes" if index < review_count else "", ""])
    print(path.read_text(encoding="utf-8"))
    if candidate == "merged" and any(not row["answer"].strip() for row in runs[1]):
        raise RuntimeError("Merged model returned empty responses. Inspect merge_check.csv.")


def main(default_mode=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=default_mode is None, default=default_mode,
                        choices=["baseline", "finetuned", "merged", "compare", "verify-merge"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    config = load_yaml_config(CONFIGS_PATH / "qlora_config.yaml")
    settings = config["evaluation"]
    OUTPUT.mkdir(exist_ok=True)
    if args.mode in ("compare", "verify-merge"):
        compare("merged" if args.mode == "verify-merge" else "finetuned", settings["review_samples"])
        return
    limit = settings["samples"] if args.limit is None else args.limit
    if limit < 1:
        parser.error("--limit must be positive")
    generate(args.mode, config, load_yaml_config(CONFIGS_PATH / "dataset_config.yaml"), limit)


if __name__ == "__main__":
    main()
