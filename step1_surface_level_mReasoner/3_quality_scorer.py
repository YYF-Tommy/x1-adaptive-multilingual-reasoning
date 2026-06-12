from comet import download_model, load_from_checkpoint
import jsonlines
import os

model = load_from_checkpoint("/wmt23-cometkiwi-da-xxl/checkpoints/model.ckpt")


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


langs=["ar", "bg", "bn", "de", "el", "es", "fi", "fr", "he", "hi", "hu", "id", "it", "ja", "ko", "ms", "nl", "pl", "pt", "ro", "ru", "sv", "sw", "th", "tl", "tr", "uk", "ur", "vi", "zh"]

source = []
with jsonlines.open(f"{project_root}/outputs/FLAN_v2_200/{model_folder}.json") as f:
    for line in f:
        source.append(line["thinking_content"].replace("<think>", "").strip().replace("</think>", "").strip())


for lang in langs:
    print("*" * 20)
    print(lang)
    data = []
    with jsonlines.open(f"{project_root}/outputs/FLAN_v2_200_thinking_self_translate/{model_folder}/{lang}.json") as f:
        for line in f:
            data.append(line["content"].replace("<content_start>", "").strip().replace("<content_end>", "").strip().replace("</content_end>", ""))
    
    scores = []
    # for src in data:
    data = [{"src": scr, "mt": mt} for scr, mt in zip(source, data)]
    model_output = model.predict(data, batch_size=8, gpus=1)
    # print(model_output)
    # scores.append(model_output[0])
    scores = model_output[0]
    os.makedirs(f"{project_root}/outputs/FLAN_v2_200_thinking_self_translate_scores/{model_folder}", exist_ok=True)
    with jsonlines.open(f"{project_root}/outputs/FLAN_v2_200_thinking_self_translate_scores/{model_folder}/{lang}.json", mode="w") as f:
        f.write(scores)
