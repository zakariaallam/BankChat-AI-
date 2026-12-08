import yaml
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_model_and_tokenizer(config_path="../../../configs/qlora_config.yaml"):
    # read the yaml file
    config_file = open(config_path)
    config = yaml.safe_load(config_file)
    config_file.close()

    model_name = config["model_name"]
    quant_settings = config["quantization"]

    # 4 bit settings from the yaml
    # compute dtype is a string in the yaml so i just use torch bfloat16 directly
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_settings["load_in_4bit"],
        bnb_4bit_quant_type=quant_settings["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=quant_settings["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    # loads the model in 4 bit on the gpu
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
    )

    # load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # qwen might not have a pad token so we use eos
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


# just a quick test when running this file directly
if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer()
    print("model loaded")
    print("memory used in gb:", model.get_memory_footprint() / 1e9)
    print("pad token:", tokenizer.pad_token)