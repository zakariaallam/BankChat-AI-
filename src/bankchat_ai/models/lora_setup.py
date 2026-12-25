from pathlib import Path

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from bankchat_ai.config import CONFIGS_PATH
from bankchat_ai.utils import load_yaml_config


def setup_lora(
    model,
    config_path: str | Path = CONFIGS_PATH / "qlora_config.yaml",
    *,
    use_gradient_checkpointing: bool = True,
):
    config = load_yaml_config(config_path)
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=use_gradient_checkpointing
        )
    return get_peft_model(model, LoraConfig(**config["lora"]))


if __name__ == "__main__":
    from bankchat_ai.models.loader import load_model_and_tokenizer

    model, _ = load_model_and_tokenizer()
    model = setup_lora(model)
    model.print_trainable_parameters()
