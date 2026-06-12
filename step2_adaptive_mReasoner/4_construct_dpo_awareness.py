import jsonlines
import json
import os
from utils.load_dataset import get_dataset
from collections import defaultdict

from pathlib import Path

current_dir = Path(__file__).parent

project_root = current_dir.parent

print(project_root)

langs_dict = json.load(open(f"{project_root}/step2_adaptive_mReasoner/utils/langs_dicts.json", "r"))

model_name = "Qwen3-4B_full_sft_0.4_FLAN-v2_epoch-3"
model_name_base = "Qwen3-4B"


# dataset_name = "CultureBank-TikTok-Sample_200"
dataset_name = "MGSM8KInstruct_200"


involved_langs = {
    "CultureBank-TikTok-Sample_200": ['ar', 'da', 'de', 'el', 'en', 'es', 'fi', 'fr', 'ga', 'gd', 'hi', 'id', 'it', 'ja', 'ko', 'mi', 'ms', 'nl', 'no', 'pl', 'pt', 'ru', 'sv', 'tl', 'zh-CN'],
    "MGSM8KInstruct_200": ['bn', 'de', 'en', 'es', 'fr', 'ja', 'ru', 'sw', 'th', 'zh'],
}

langs = involved_langs[dataset_name]

save_all = []

template = open(f"{project_root}/step2_adaptive_mReasoner/self_awareness_template.txt", "r").read()

for lang in langs:
    questions = get_dataset(dataset_name, lang)

    if dataset_name == "MGSM8KInstruct_200" and (lang == "zh" or lang == "ru"):
        thinking_in_native = []
        with jsonlines.open(f"{project_root}/output_scoring/ds_judgement/{dataset_name}/{model_name_base}/{lang}.json") as f:
            for line in f:
                thinking_in_native.append(line)

        thinking_in_en = []
        with jsonlines.open(f"{project_root}/output_scoring/ds_judgement/{dataset_name}/{model_name}/thinking_in_en/{lang}.json") as f:
            for line in f:
                thinking_in_en.append(line)

        thinking_data_en = []
        with jsonlines.open(f"{project_root}/outputs/{dataset_name}/{model_name}/thinking_in_en/{lang}.json") as f:
            for line in f:
                thinking_data_en.append(line["thinking_content"])

        thinking_data_native = []
        with jsonlines.open(f"{project_root}/outputs/{dataset_name}/{model_name_base}/{lang}.json") as f:
            for line in f:
                thinking_data_native.append(line["thinking_content"])

    else:
        if lang != "en":
            thinking_in_native = []
            with jsonlines.open(f"{project_root}/output_scoring/ds_judgement/{dataset_name}/{model_name}/thinking_in_{lang}/{lang}.json") as f:
                for line in f:
                    thinking_in_native.append(line)

        thinking_in_en = []
        with jsonlines.open(f"{project_root}/output_scoring/ds_judgement/{dataset_name}/{model_name_base}/{lang}.json") as f:
            for line in f:
                thinking_in_en.append(line)

        thinking_data_en = []
        with jsonlines.open(f"{project_root}/outputs/{dataset_name}/{model_name_base}/{lang}.json") as f:
            for line in f:
                thinking_data_en.append(line["thinking_content"])

        if lang != "en":
            thinking_data_native = []
            with jsonlines.open(f"{project_root}/outputs/{dataset_name}/{model_name}/thinking_in_{lang}/{lang}.json") as f:
                for line in f:
                    thinking_data_native.append(line["thinking_content"])
        
    save = []

    tmp = {}
    for question, native, en, thinking_pred_native, thinking_pred_en in zip(questions, thinking_in_native, thinking_in_en, thinking_data_native, thinking_data_en):
        try:
            native_score = float(native["judgement"])
        except (ValueError, TypeError, KeyError):
            native_score = 0
        try:
            en_score = float(en["judgement"])
        except (ValueError, TypeError, KeyError):
            en_score = 0
        if native_score == 0 and en_score == 0:
            continue
        
        # tmp = {}
        # tmp["instruction"] = template.replace("{question}", question)
        tmp = {}
        tmp["conversations"] = [{"from": "human", "value": template.replace("{question}", question)}]

        if lang == 'en':
            if en_score > 0:
                if len(en["pred"].split(f"\n</think>\n\n")) > 1:
                    en["pred"] = en["pred"].split(f"\n</think>\n\n")[-1]
                if not "<think>" in en["pred"] and not "</think>" in en["pred"]:
                    tmp["output"] = "<think>\n\n</think>\n\nEnglish"
                    save.append(tmp)
                    save_all.append(tmp)
        
        if en_score > native_score and en_score > 0:
            if len(en["pred"].split(f"\n</think>\n\n")) > 1:
                en["pred"] = en["pred"].split(f"\n</think>\n\n")[-1]
            if not "<think>" in en["pred"] and not "</think>" in en["pred"]:
                # tmp["output"] = "<think>\n\n</think>\n\nEnglish"
                tmp["chosen"] = {"from": "gpt", "value": "<think>\n\n</think>\n\nEnglish"}
                tmp["rejected"] = {"from": "gpt", "value": f"<think>\n\n</think>\n\n{langs_dict[lang]}"}
                save.append(tmp)
                save_all.append(tmp)
                
        elif en_score < native_score and native_score > 0:
            if len(native["pred"].split(f"{langs_dict[lang]}_end>\n</think>\n\n")) > 1:
                native["pred"] = native["pred"].split(f"{langs_dict[lang]}_end>\n</think>\n\n")[-1]
            if not "_start>" in native["pred"] and not "_end>" in native["pred"]:
                # tmp["output"] = f"<think>\n\n</think>\n\n{langs_dict[lang]}"
                tmp["chosen"] = {"from": "gpt", "value": f"<think>\n\n</think>\n\n{langs_dict[lang]}"}
                tmp["rejected"] = {"from": "gpt", "value": f"<think>\n\n</think>\n\nEnglish"}
                save.append(tmp)
                save_all.append(tmp)

    
    os.makedirs(f"{project_root}/output_4dpo_awareness_neq_>0/{dataset_name}/{model_name}", exist_ok=True)
    with open(f"{project_root}/output_4dpo_awareness_neq_>0/{dataset_name}/{model_name}/{lang}.json", 'w', encoding='utf-8') as f:
        json.dump(save, f, ensure_ascii=False, indent=2)

print(len(save_all))
with open(f"{project_root}/output_4dpo_awareness_neq_>0/{dataset_name}_{model_name}_awareness_neq_>0.json", 'w', encoding='utf-8') as f:
        json.dump(save_all, f, ensure_ascii=False, indent=2)
