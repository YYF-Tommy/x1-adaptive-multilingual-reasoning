from transformers import AutoModelForCausalLM, AutoTokenizer
import os
from tqdm.auto import tqdm
import jsonlines
import json
import argparse


from pathlib import Path

current_dir = Path(__file__).parent

project_root = current_dir.parent

print(project_root)


parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str)

args = parser.parse_args()

model_name = args.model_name




model_folder = model_name.split('/')[-1]

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

print(model.generation_config)

def flan_v2_sample():
    prompts = []
    with jsonlines.open(f"{project_root}/data/flan_v2/flan_v2_data_200.json", 'r') as f:
        for line in f:
            question = line["messages"][0]["content"]
            prompts.append(question)
    return prompts
            

prompts = flan_v2_sample()

outputs = []

for prompt in tqdm(prompts):
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        # enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
        enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
    )

    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    print(len(model_inputs.input_ids[0]))
    # conduct text completion
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=32768,
        do_sample=False,
    )
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

    try:
        token_id = tokenizer.convert_tokens_to_ids("</think>")
        # rindex finding token_id (</think>)
        index = len(output_ids) - output_ids[::-1].index(token_id)
    except ValueError:
        index = 0

    thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

    outputs.append({"thinking_content": thinking_content, "content": content})


os.makedirs(f"{project_root}/outputs/FLAN_v2_200", exist_ok=True)
with jsonlines.open(f"{project_root}/outputs/FLAN_v2_200/{model_folder}.json", 'w') as f_write:
    for line in outputs:
        f_write.write(line)
