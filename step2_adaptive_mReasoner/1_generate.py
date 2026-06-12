from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import os
from tqdm.auto import tqdm
import jsonlines
import json
import argparse
from utils.load_dataset import get_dataset
import logging
from utils.generation_sample import generate_repeat_thinking_stop, generate_vanilla
import torch

from pathlib import Path

current_dir = Path(__file__).parent

project_root = current_dir.parent

print(project_root)
# import sys
# sys.path.append(project_root)


parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str)
parser.add_argument("--dataset", type=str)
parser.add_argument("--dataset_lang", type=str)
parser.add_argument("--thinking_mode", action="store_true", help="Enable thinking mode")
parser.add_argument("--thinking_lang", type=str)

args = parser.parse_args()

import logging
logging.basicConfig(level=logging.INFO)
logging.info(f"Parsed arguments: {args}")

model_name = args.model_name
dataset = args.dataset
dataset_lang = args.dataset_lang
thinking_mode = args.thinking_mode
thinking_lang = args.thinking_lang

if "lora" in model_name or "full" in model_name:
    model_folder = model_name.split('/')[-4:]
    model_folder = '_'.join(model_folder)
else:
    model_folder = model_name.split('/')[-1]

# 创建输出路径
if thinking_mode == True:
    if "lora" in model_name or "full" in model_name:
        save_path = f"{project_root}/outputs/{dataset}/{model_folder}/thinking_in_{thinking_lang}"
    else:
        save_path = f"{project_root}/outputs/{dataset}/{model_folder}"
else:
    save_path = f"{project_root}/outputs/{dataset}/{model_folder}/non-thinking"
os.makedirs(save_path, exist_ok=True)

logging.info(f"Save path: {save_path}")

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)
print(model.generation_config)
langs_dict = json.load(open("utils/langs_dicts.json", "r"))

outputs = []
prompts = get_dataset(dataset, dataset_lang)

# with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
for i, prompt in enumerate(tqdm(prompts)):
    # prompt = prompt + f"<think>\n<Spanish>"
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking_mode # Switches between thinking and non-thinking modes. Default is True.
    )
    if ("lora" in model_name or "full" in model_name) and thinking_mode == True:
        if thinking_lang == "auto":
            text = text + f"<think>\n"
        else:
            text = text + f"<think>\n<{langs_dict[thinking_lang]}_start>\n"
    
    if i == 0:
        print("Input: ", repr(text))

    if "lora" in model_name or "full" in model_name:
        thinking_content, content, flag = generate_repeat_thinking_stop(model, tokenizer, text, langs_dict[thinking_lang], max_new_tokens=32768)
    else:
        thinking_content, content, flag = generate_vanilla(model, tokenizer, text, max_new_tokens=32768)

    outputs.append({"thinking_content": thinking_content, "content": content, "flag": flag})

with jsonlines.open(f"{save_path}/{dataset_lang}.json", 'w') as f_write:
    for line in outputs:
        f_write.write(line)