import argparse
import sys
from pathlib import Path

from bankchat_ai.config import CONFIGS_PATH, ROOT
from bankchat_ai.inference import vllm_backend
from bankchat_ai.utils import load_yaml_config

_MODEL_CACHE: tuple | None = None


def load_model(
    qlora_config_path: str | Path = CONFIGS_PATH / "qlora_config.yaml",
    adapter_path: str | Path | None = None,
):
    from peft import PeftModel
    from bankchat_ai.models.loader import load_model_and_tokenizer

    model, tokenizer = load_model_and_tokenizer(str(qlora_config_path))
    if adapter_path:
        adapter = Path(adapter_path)
        if not adapter.exists():
            raise FileNotFoundError(f"Adapter directory not found: '{adapter}'.")
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return model, tokenizer


def generate_response(model, tokenizer, messages, max_new_tokens=256, **options):
    import torch

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            **options,
        )

    new_tokens = outputs[0][input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def validate_prompt(prompt: str, max_chars: int = 2000) -> str:
    if not isinstance(prompt, str):
        raise ValueError("Prompt must be a string.")
    cleaned = prompt.strip()
    if not cleaned:
        raise ValueError("Prompt cannot be empty or whitespace only.")
    if len(cleaned) > max_chars:
        raise ValueError(f"Prompt is too long ({len(cleaned)} chars; max {max_chars}).")
    return cleaned


def predict(
    prompt: str,
    qlora_config_path: str | Path = CONFIGS_PATH / "qlora_config.yaml",
    dataset_config_path: str | Path = CONFIGS_PATH / "dataset_config.yaml",
    adapter_path: str | Path | None = None,
    use_adapter: bool = True,
    max_new_tokens: int = 256,
    backend: str = "local",
) -> str:
    global _MODEL_CACHE

    if max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be a positive integer.")
    if backend not in ("local", "vllm"):
        raise ValueError(f"Unknown backend: {backend}")
    dataset_cfg = load_yaml_config(dataset_config_path)
    max_seq_length = int(dataset_cfg.get("max_seq_length", 500))
    cleaned_prompt = validate_prompt(prompt, max_chars=max_seq_length * 4)

    messages = [
        {"role": "system", "content": dataset_cfg["system_prompt"]},
        {"role": "user", "content": cleaned_prompt},
    ]
    if backend == "vllm":
        if adapter_path is not None or not use_adapter:
            raise ValueError("vLLM serves the merged model. Adapter flags are local only.")
        return vllm_backend.chat(messages, max_new_tokens)

    config = Path(qlora_config_path).resolve()
    adapter = None
    if use_adapter:
        adapter = (
            Path(adapter_path).resolve()
            if adapter_path
            else ROOT / load_yaml_config(config)["paths"]["adapter_dir"]
        )
    key = (config, adapter)
    if _MODEL_CACHE is None or _MODEL_CACHE[0] != key:
        _MODEL_CACHE = None
        _MODEL_CACHE = (key, load_model(config, adapter_path=adapter))
    model, tokenizer = _MODEL_CACHE[1]
    response = generate_response(model, tokenizer, messages, max_new_tokens=max_new_tokens)
    if not response:
        raise RuntimeError("Model returned an empty response.")
    return response


def main() -> int:
    parser = argparse.ArgumentParser(description="Run BankChat AI inference.")
    parser.add_argument("prompt", help="Customer prompt to send to the assistant.")
    parser.add_argument("--backend", choices=("local", "vllm"), default="local")
    parser.add_argument("--adapter-dir", default=None, help="Override LoRA adapter directory.")
    parser.add_argument("--no-adapter", action="store_true", help="Run base model without adapter.")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Maximum tokens to generate.")
    args = parser.parse_args()

    try:
        answer = predict(
            args.prompt,
            backend=args.backend,
            adapter_path=args.adapter_dir,
            use_adapter=not args.no_adapter,
            max_new_tokens=args.max_new_tokens,
        )
        print(answer)
        return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
