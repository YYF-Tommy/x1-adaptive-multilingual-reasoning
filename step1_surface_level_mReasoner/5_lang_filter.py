import jsonlines
import json
import os
import fasttext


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


path_to_pretrained_model = "/fasttext/lid.176.bin"


fmodel = fasttext.load_model(path_to_pretrained_model)


def getLanguage(articleTxt):
    articleTxt = articleTxt.replace("\n", " ")
    langPred = fmodel.predict(articleTxt)  # ([['__label__en']], [array([0.9331119], dtype=float32)]
    language = langPred[0][0].replace("__label__", "")
    confidence = langPred[1][0]
    # if confidence > 0.9:
    return language, confidence


langs=["ar", "bg", "bn", "de", "el", "en", "es", "fi", "fr", "he", "hi", "hu", "id", "it", "ja", "ko", "ms", "nl", "pl", "pt", "ro", "ru", "sv", "sw", "th", "tl", "tr", "uk", "ur", "vi", "zh"]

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

save_all = []
for lang in langs:
    save = []
    with jsonlines.open(f"{project_root}/outputs/FLAN_v2_200_thinking_self_translate/{model_folder}_0.4/{lang}.json", 'r') as f:
        for line in f:
            instruction = line["prompt"]
            if "<content_start>" in line["thinking_content_mt"] and "<content_end>" in line["thinking_content_mt"]:
                start = line["thinking_content_mt"].find("<content_start>") + len("<content_start>")
                end = line["thinking_content_mt"].find("<content_end>")
                thinking_content_mt = line["thinking_content_mt"][start:end].strip().replace("<content_start>", "").replace("<content_end>", "").replace("</content_end>", "").replace("</content_start>", "")
            else:
                thinking_content_mt = line["thinking_content_mt"].replace("<content_start>", "").replace("<content_end>", "").replace("</content_end>", "").replace("</content_start>", "")
            content = line["content"]
            output = f"<think>\n<{langs_dict[lang]}_start>\n{thinking_content_mt}\n<{langs_dict[lang]}_end>\n</think>\n\n{content}"
            
            lang_recog, confidence = getLanguage(thinking_content_mt)
            print(lang_recog, confidence, lang == lang_recog)
            if lang == lang_recog:
                save.append({"instruction": instruction, "output": output})
            
            # save.append({"instruction": instruction, "output": output})
    save_all.extend(save)
    os.makedirs(f"{project_root}/outputs/FLAN_v2_200_thinking_self_translate/{model_folder}_0.4_construct_lang", exist_ok=True)
    with open(f"{project_root}/outputs/FLAN_v2_200_thinking_self_translate/{model_folder}_0.4_construct_lang/{lang}.json", 'w', encoding='utf-8') as f:
        json.dump(save, f, ensure_ascii=False, indent=2)

with open(f"{project_root}/Training/data_FLAN/{model_folder}_0.4_construct_lang.json", 'w', encoding='utf-8') as f:
    json.dump(save_all, f, ensure_ascii=False, indent=2)
