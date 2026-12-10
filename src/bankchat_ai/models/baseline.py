import os
import json
from loader import load_model_and_tokenizer

# settings
test_file = "data/processed/test.jsonl"
output_file = "outputs/baseline_responses.jsonl"
number_of_examples = 100
max_new_tokens = 256

# load the base model in 4 bit with no adapter
model, tokenizer = load_model_and_tokenizer()

# read the test file
test_file_handle = open(test_file)
lines = test_file_handle.readlines()
test_file_handle.close()

# only keep the first examples so it does not take forever
lines = lines[:number_of_examples]

results = []

for line in lines:
    example = json.loads(line)
    messages = example["messages"]

    # system and user go to the model and the assistant message is the reference
    prompt_messages = messages[:2]
    reference = messages[2]["content"]

    # turn the messages into the text the model expects
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    # do_sample false so the answers are always the same
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )

    # remove the prompt part and keep only the new tokens
    prompt_length = inputs["input_ids"].shape[1]
    new_tokens = output_ids[0][prompt_length:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)

    results.append({
        "question": prompt_messages[1]["content"],
        "reference": reference,
        "baseline_response": response,
    })
    print(len(results), "done")

# save everything for the comparison later
os.makedirs("outputs", exist_ok=True)
output_handle = open(output_file, "w", encoding="utf-8")
for result in results:
    output_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
output_handle.close()

print("saved to", output_file)
