from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import os
from tqdm.auto import tqdm
import jsonlines
import sys
from translate_sample import translate_non_think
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

def flan_v2_sample_thinking_translate(model, lang):
    prompts = []
    with jsonlines.open(f"{project_root}/outputs/FLAN_v2_200/{model}.json", 'r') as f:
        for line in f:
            thinking_content = line["thinking_content"].replace("<think>", "").strip().replace("</think>", "").strip()
            prompt = f"Please translate the following content within <content_start> and <content_end> into {langs_dict[lang]} rather than answering the question.\n<content_start>{thinking_content}<content_end>"
            prompts.append(prompt)
            # break
    return prompts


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

langs=["ar", "bg", "bn", "de", "el", "en", "es", "fi", "fr", "he", "hi", "hu", "id", "it", "ja", "ko", "ms", "nl", "pl", "pt", "ro", "ru", "sv", "sw", "th", "tl", "tr", "uk", "ur", "vi", "zh"]


print(len(langs))
for lang in langs:

    prompts = flan_v2_sample_thinking_translate(model_folder, lang)

    outputs = []

    for i, prompt in tqdm(enumerate(prompts)):
        prompt = prompt + f"\nPlease give me the translation result directly without any additional explanation."
        messages = [
            {"role": "user", "content": prompt}
        ]
        
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
            # enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
        )
        # text += '\n</think>'

        print(text)

        thinking_content, content = translate_non_think(model, tokenizer, text, max_new_tokens=32768)
        
        outputs.append({"thinking_content": thinking_content, "content": content})


    os.makedirs(f"{project_root}/outputs/FLAN_v2_200_thinking_self_translate/{model_folder}", exist_ok=True)
    with jsonlines.open(f"{project_root}/outputs/FLAN_v2_200_thinking_self_translate/{model_folder}/{lang}.json", 'w') as f_write:
        for line in outputs:
            f_write.write(line)
    # break