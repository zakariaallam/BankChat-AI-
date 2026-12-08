import yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from loader import load_model_and_tokenizer



def setup_lora(model, config_path="../../../configs/qlora_config.yaml"):
    # read the yaml file
    config_file = open(config_path)
    config = yaml.safe_load(config_file)
    config_file.close()

    lora = config["lora"]

    # build the lora config from the yaml values
    lora_config = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["lora_alpha"],
        lora_dropout=lora["lora_dropout"],
        bias=lora["bias"],
        task_type=lora["task_type"],
        target_modules=lora["target_modules"],
    )

    # get the 4 bit model ready for training
    model = prepare_model_for_kbit_training(model)

    # add the adapter
    model = get_peft_model(model, lora_config)

    return model


# quick test when running this file directly
if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer()
    model = setup_lora(model)

    # print trainable parameters
    model.print_trainable_parameters()