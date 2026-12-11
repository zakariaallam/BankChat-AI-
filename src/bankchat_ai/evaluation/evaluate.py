import torch 
from collections import Counter



def generate_answer(model,question,tokenizer):
    inputs = tokenizer(
        question,
        return_tensors="pt"
    ).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_simple=False,
            pad_token_id=tokenizer.pad_token_id
        )
        
        input_length = inputs['input_ids'].shape[1]
        
        answer = tokenizer.decode(
            outputs[0][input_length:],
            skip_special_tokens = True
        )
        
        return answer.strip()

       
    
def token_f1(prediction, reference):

    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()

    common = Counter(pred_tokens) & Counter(ref_tokens)

    common_count = sum(common.values())

    if common_count == 0:
        return 0.0

    precision = common_count / len(pred_tokens)
    recall = common_count / len(ref_tokens)

    return 2 * precision * recall / (precision + recall)


def average_length(results):
    lengths = [
        len(item["answer"].split())
        for item in results
    ]

    return sum(lengths) / len(lengths) if lengths else 0


