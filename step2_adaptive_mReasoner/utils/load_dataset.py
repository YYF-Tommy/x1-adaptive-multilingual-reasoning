import jsonlines
import os
import json

from pathlib import Path

current_dir = Path(__file__).parent

current_dir = current_dir.parent

project_root = current_dir.parent

print(project_root)


without_explanation = {
    "en": "Please give me the answer directly after thinking without any additional explanation.",
    "ar": "أرجو أن تعطيني الإجابة مباشرة بعد التفكير دون أي تفسير إضافي.",
    "bn": "অনুগ্রহ করে আর কোনও ব্যাখ্যা না দিয়ে ভেবেচিন্তে সরাসরি উত্তরটি দিন।",
    
    "de": "Bitte geben Sie mir die Antwort direkt nach dem Nachdenken ohne weitere Erklärung.",
    "fr": "S'il vous plaît, donnez-moi la réponse directement après avoir réfléchi sans aucune explication supplémentaire.",
    "hi": "कृपया बिना किसी अतिरिक्त स्पष्टीकरण के विचार करने के बाद मुझे सीधे उत्तर दें।",
    "zh": "请在思考后直接给我答案，无需任何额外解释。",
    "es": "Por favor, deme la respuesta directamente después de pensarlo sin ninguna explicación adicional.",
    "id": "Tolong berikan saya jawaban langsung setelah berpikir tanpa penjelasan tambahan apa pun.",
    "it": "Per favore, dammi la risposta subito, dopo averci pensato, senza ulteriori spiegazioni.",
    "ja": "追加の説明なしで、考えた後に直接答えてください。",
    "ko": "추가 설명 없이 생각한 대로 바로 답변해 주세요.",
    "kk": "Ешбір қосымша түсіндірместен ойланғаннан кейін маған тікелей жауап беріңіз.",
    "pt": "Por favor, dê-me a resposta imediatamente após pensar, sem qualquer explicação adicional.",
    "sw": "Tafadhali nipe jibu moja kwa moja baada ya kufikiria bila maelezo yoyote ya ziada.",
    "yo": "Jọwọ fun mi ni idahun taara lẹhin ironu laisi alaye afikun.",
}

def get_dataset(dataset, lang):
    if dataset =="MGSM8KInstruct_200":
        return mgsminstruct(lang)[0:200]
    elif dataset == "CultureBank-TikTok-Sample_200":
        return culturebank_tiktok_sample_200(lang)
    else:
        raise ValueError(f"Dataset '{dataset}' not found!")

def mgsminstruct(lang):
    prompts = []
    with jsonlines.open(f"{project_root}/data/MGSM8KInstruct/split/{lang}.json") as f:
        for line in f:
            prompts.append(line["question"])
    return prompts


def culturebank_tiktok_sample_200(lang):
    prompts = []
    with jsonlines.open(f"{project_root}/data/CultureBank/culturebank_tiktok_sample_200/split/{lang}.json") as f:
        for line in f:
            prompts.append(line["eval_question"])
    return prompts