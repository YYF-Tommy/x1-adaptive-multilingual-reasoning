import jsonlines
import json
import os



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

def flan_v2_sample():
    prompts = []
    with jsonlines.open(f"{project_root}/data/flan_v2/flan_v2_data_200.json", 'r') as f:
        for line in f:
            question = line["messages"][0]["content"]
            prompts.append(question)
    return prompts

langs=["ar", "bg", "bn", "de", "el", "en", "es", "fi", "fr", "he", "hi", "hu", "id", "it", "ja", "ko", "ms", "nl", "pl", "pt", "ro", "ru", "sv", "sw", "th", "tl", "tr", "uk", "ur", "vi", "zh"]
# langs.remove("en")

num_dict = {}

langs_dict = {
    "am": "Amharic",
    "ar": "Arabic",
    "bg": "Bulgarian",
    "bn": "Bengali",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "th": "Thai",
    "tl": "Tagalog",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "zh": "Chinese"
}

prompts = flan_v2_sample()
thinking_contents = []
contents = []

with jsonlines.open(f"{project_root}/outputs/FLAN_v2_200/{model_folder}.json") as f:
    for line in f:
        thinking_contents.append(line["thinking_content"])
        contents.append(line["content"])



for lang in langs:
    if lang == "en":
        save = []
        for prompt, thinking_content, content in zip(prompts, thinking_contents, contents):
            save.append({"prompt": prompt, "thinking_content": thinking_content, "content": content, "thinking_content_mt": thinking_content.replace("<think>", "").replace("</think>", "").strip(), "score": "NA", "thinking_language_abbr": lang, "thinking_language": langs_dict[lang]})
    else:
        mt_results = []
        mt_scores = []
        with jsonlines.open(f"{project_root}/outputs/FLAN_v2_200_thinking_self_translate/{model_folder}/{lang}.json") as f:
            for line in f:
                mt_results.append(line["content"])
        with open(f"{project_root}/outputs/FLAN_v2_200_thinking_self_translate_scores/{model_folder}/{lang}.json") as f:
            mt_scores = json.load(f)
        save = []
        for mt_result, mt_score, prompt, thinking_content, content in zip(mt_results, mt_scores, prompts, thinking_contents, contents):
            if mt_score >= 0.4:
                save.append({"prompt": prompt, "thinking_content": thinking_content, "content": content, "thinking_content_mt": mt_result, "score": mt_score, "thinking_language_abbr": lang, "thinking_language": langs_dict[lang]})
        num_dict[lang] = len(save)
        os.makedirs(f"{project_root}/outputs/FLAN_v2_200_thinking_self_translate/{model_folder}_0.4", exist_ok=True)
    
    with jsonlines.open(f"{project_root}/outputs/FLAN_v2_200_thinking_self_translate/{model_folder}_0.4/{lang}.json", mode="w") as f:
        for line in save:
            f.write(line)
