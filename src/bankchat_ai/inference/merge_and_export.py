from transformers import AutoModelForCausalLM
from peft import PeftModel
import torch

from bankchat_ai.config import CONFIGS_PATH, ROOT
from bankchat_ai.models.loader import tokenizer_auto
from bankchat_ai.utils import load_yaml_config


def merge_and_export():
    # read the model and output paths
    config_path = CONFIGS_PATH / "qlora_config.yaml"
    config = load_yaml_config(config_path)

    model_name = config["model_name"]
    adapter_path = ROOT / config["paths"]["adapter_dir"]
    output_path = ROOT / config["paths"]["merged_dir"]

    # load the base model without quantization
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    # add the adapter and merge its weights into the base model
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model = model.merge_and_unload(safe_merge=True)

    # save the merged model and tokenizer
    tokenizer = tokenizer_auto(model_name)

    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    print(f"Merged model and tokenizer saved to {output_path}")


if __name__ == "__main__":
    merge_and_export()
