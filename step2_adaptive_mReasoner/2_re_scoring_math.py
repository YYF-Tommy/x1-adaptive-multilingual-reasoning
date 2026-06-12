import jsonlines
import os
import numpy as np
import string
from tqdm.auto import tqdm
from openai import OpenAI
from utils.load_dataset import get_dataset
import openai
import re

from pathlib import Path

current_dir = Path(__file__).parent

project_root = current_dir.parent

print(project_root)

##############################

def gsm8k_postprocess(text: str) -> str:
    text = re.sub(r"(\d),(\d)", "\g<1>\g<2>", text)  # 处理形如 123,456
    res = re.findall(r"(\d+(\.\d+)?)", text)  # 匹配 123456.789
    if len(res) > 0:
        num_str = res[-1][0]
        return str(num_str)
    else:
        return None

def is_equal(pred, refer):
    return pred == refer

def match(pred, gold):
    gold = gsm8k_postprocess(gold)
    pred = gsm8k_postprocess(pred)
    print(gold, pred, is_equal(pred, gold))
    if is_equal(pred, gold):
        return True
    else:
        return False

##############################

model_name = "Qwen3-4B_full_sft_0.4_FLAN-v2_epoch-3"
model_name_base = "Qwen3-4B"

# dataset_name = "CultureBank-TikTok-Sample"

dataset_name = "MGSM8KInstruct_200"

involved_langs = {
    "MGSM8KInstruct_200": ['bn', 'de', 'en', 'es', 'fr', 'ja', 'ru', 'sw', 'th', 'zh'],
}

langs = involved_langs[dataset_name]

for lang in langs:
    print(f"Processing {lang}...")

    golds = []
    with jsonlines.open(f"{project_root}/data/MGSM8KInstruct/split/{lang}.json") as f:
        for line in f:
            golds.append(line["answer"])
    golds = golds
    
    preds = []
    with jsonlines.open(f"{project_root}/outputs/{dataset_name}/{model_name_base}/{lang}.json") as f:
        for line in f:
            preds.append(line["content"])
    preds = preds

    results = []
    for gold, pred in tqdm(zip(golds, preds)):
        if match(pred, gold):
            response = 10
        else:
            response = 0
        results.append({"pred": pred, "gold": gold, "judgement": response})
    

    os.makedirs(f"{project_root}/outputs/re_scoring/{dataset_name}/{model_name_base}", exist_ok=True)
    with jsonlines.open(f"{project_root}/outputs/re_scoring/{dataset_name}/{model_name_base}/{lang}.json", "w") as f:
        for result in results:
            f.write(result)



for lang in langs:
    if lang == "en":
        continue
    
    if lang in ['bn', 'de', 'en', 'es', 'fr', 'ja', 'sw', 'th']:
        print(f"Processing {lang}...")
        # questions = get_dataset(dataset_name, lang)

        golds = []
        with jsonlines.open(f"{project_root}/data/MGSM8KInstruct/split/{lang}.json") as f:
            for line in f:
                golds.append(line["answer"])
        golds = golds
        
        preds = []
        with jsonlines.open(f"{project_root}/outputs/{dataset_name}/{model_name}/thinking_in_{lang}/{lang}.json") as f:
            for line in f:
                preds.append(line["content"])

        results = []
        for gold, pred in tqdm(zip(golds, preds)):
            if match(pred, gold):
                response = 10
            else:
                response = 0
            results.append({"pred": pred, "gold": gold, "judgement": response})
        
        os.makedirs(f"{project_root}/outputs/re_scoring/{dataset_name}/{model_name}/thinking_in_en", exist_ok=True)
        with jsonlines.open(f"{project_root}/outputs/re_scoring/{dataset_name}/{model_name}/thinking_in_en/{lang}.json", "w") as f:
            for result in results:
                f.write(result)
    
    if lang == "ru" or lang == "zh":
        print(f"Processing {lang}...")
        golds = []
        with jsonlines.open(f"{project_root}/data/MGSM8KInstruct/split/{lang}.json") as f:
            for line in f:
                golds.append(line["answer"])
        golds = golds
        
        preds = []
        with jsonlines.open(f"{project_root}/outputs/{dataset_name}/{model_name}/thinking_in_en/{lang}.json") as f:
            for line in f:
                preds.append(line["content"])

        results = []
        for gold, pred in tqdm(zip(golds, preds)):
            if match(pred, gold):
                response = 10
            else:
                response = 0
            results.append({"pred": pred, "gold": gold, "judgement": response})
        
        os.makedirs(f"{project_root}/outputs/re_scoring/{dataset_name}/{model_name}/thinking_in_en", exist_ok=True)
        with jsonlines.open(f"{project_root}/outputs/re_scoring/{dataset_name}/{model_name}/thinking_in_en/{lang}.json", "w") as f:
            for result in results:
                f.write(result)