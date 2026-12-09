from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from bankchat_ai.config import CONFIGS_PATH
from bankchat_ai.utils import load_yaml_config


def tokenizer_auto(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
    return tokenizer


def apply_chat_template(data, tokenizer):
    """Render the prepared conversations for the notebook's tokenizer preview."""
    return [
        tokenizer.apply_chat_template(
            example["message"], tokenize=False, add_generation_prompt=True
        )
        for example in data
    ]


def training_max_length(tokenizer, system_prompt: str, max_length: int) -> int:
    system_ids = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}], tokenize=True, return_dict=False
    )
    system_tokens = len(system_ids)
    if system_tokens >= max_length:
        # Reserve the configured token budget for the user and assistant exchange.
        max_length += system_tokens
        print(f"Using max_length={max_length} to include the {system_tokens}-token system prompt.")
    return max_length


def load_model_and_tokenizer(config_path: str | Path = CONFIGS_PATH / "qlora_config.yaml"):
    config = load_yaml_config(config_path)
    model_name = config["model_name"]
    quantization = config["quantization"]
    model_options = {}
    if quantization["load_in_4bit"]:
        model_options["quantization_config"] = BitsAndBytesConfig(**quantization)

    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", **model_options)
    return model, tokenizer_auto(model_name)


if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer()
    print("model loaded")
    print("memory used in gb:", model.get_memory_footprint() / 1e9)
    print("pad token:", tokenizer.pad_token)
