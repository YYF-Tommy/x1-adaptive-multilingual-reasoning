import jsonlines
import os
import numpy as np
import string
from tqdm.auto import tqdm
from utils.load_dataset import get_dataset
import openai
from openai import OpenAI

from pathlib import Path

current_dir = Path(__file__).parent

project_root = current_dir.parent

print(project_root)

client = OpenAI(api_key="xxx", base_url="https://api.deepseek.com")

def chat(prompt):
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": prompt},
            ],
            stream=False
        )
    except openai.BadRequestError as e:
        if 'Content Exists Risk' in str(e):
            print('Warning: Content Exists Risk, skipping.')
            return "Content Exists Risk"
        else:
            raise e
    return response.choices[0].message.content

model_name_base = "Qwen3-4B"
model_name = "Qwen3-4B_full_sft_0.4_FLAN-v2_epoch-3"

dataset_name = "CultureBank-TikTok-Sample_200"

involved_langs = {
    "CultureBank-TikTok-Sample_200": ['ar', 'da', 'de', 'el', 'en', 'es', 'fi', 'fr', 'ga', 'gd', 'hi', 'id', 'it', 'ja', 'ko', 'mi', 'ms', 'nl', 'no', 'pl', 'pt', 'ru', 'sv', 'tl', 'zh-CN']
}

langs = involved_langs[dataset_name]

for lang in langs:
    print(f"Processing {lang}...")
    questions = get_dataset(dataset_name, lang)
    prompt_template = open(f"{project_root}/step2_adaptive_mReasoner/culture_template.txt", "r").read()

    golds = []
    with jsonlines.open(f"{project_root}/data/CultureBank/culturebank_tiktok_sample_200/split/{lang}.json") as f:
        for line in f:
            golds.append(line["eval_whole_desc"])
    
    preds = []
    with jsonlines.open(f"{project_root}/outputs/{dataset_name}/{model_name_base}/{lang}.json") as f:
        for line in f:
            preds.append(line["content"])

    results = []
    for question, gold, pred in tqdm(zip(questions, golds, preds)):
        prompt = prompt_template.replace("{question}", question).replace("{model_response}", pred).replace("{cultural_knowledge_description}", gold)
        # print(prompt)
        response = chat(prompt)
        # print(response)
        results.append({"pred": pred, "gold": gold, "judgement": response})
    
    os.makedirs(f"{project_root}/outputs/ds_scoring/{dataset_name}/{model_name_base}", exist_ok=True)
    with jsonlines.open(f"{project_root}/outputs/ds_scoring/{dataset_name}/{model_name_base}/{lang}.json", "w") as f:
        for result in results:
            f.write(result)

    
for lang in langs:
    print(f"Processing {lang}...")
    questions = get_dataset(dataset_name, lang)
    prompt_template = open(f"{project_root}/step2_adaptive_mReasoner/culture_template.txt", "r").read()

    golds = []
    with jsonlines.open(f"{project_root}/data/CultureBank/culturebank_tiktok_sample_200/split/{lang}.json") as f:
        for line in f:
            golds.append(line["eval_whole_desc"])
    
    preds = []
    with jsonlines.open(f"{project_root}/outputs/{dataset_name}/{model_name}/thinking_in_{lang}/{lang}.json") as f:
        for line in f:
            preds.append(line["content"])

    results = []
    for question, gold, pred in tqdm(zip(questions, golds, preds)):
        prompt = prompt_template.replace("{question}", question).replace("{model_response}", pred).replace("{cultural_knowledge_description}", gold)
        # print(prompt)
        response = chat(prompt)
        # print(response)
        results.append({"pred": pred, "gold": gold, "judgement": response})
    
    os.makedirs(f"{project_root}/outputs/ds_scoring/{dataset_name}/{model_name}", exist_ok=True)
    with jsonlines.open(f"{project_root}/outputs/ds_scoring/{dataset_name}/{model_name}/{lang}.json", "w") as f:
        for result in results:
            f.write(result)