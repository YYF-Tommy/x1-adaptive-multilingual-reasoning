from transformers import StoppingCriteria, StoppingCriteriaList
import logging
import re

def extract_lang_from_thinking_content(thinking_content):
    """
    从thinking_content中找到第一个<XXX_start>，并提取出XXX
    """
    match = re.search(r'<([A-Za-z0-9_]+)_start>', thinking_content)
    if match:
        return match.group(1)
    return None


class RepeatCharBlockStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length, block_size=50):
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.block_size = block_size
        self.flag = False

    def __call__(self, input_ids, scores, **kwargs):
        new_text = self.tokenizer.decode(input_ids[0, self.prompt_length:], skip_special_tokens=True)
        if len(new_text) < 2 * self.block_size:
            return False
        last_block = new_text[-self.block_size:]
        # 检查last_block是否在前面的字符串中出现过
        if last_block in new_text[:-self.block_size]:
            self.flag = True
            return True
        return False

def generate_repeat_thinking_stop(model, tokenizer, text, thinking_language, max_new_tokens=32768):
    # 第一阶段：生成思考内容
    # 得到input_ids的长度
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    prompt_length = len(model_inputs.input_ids[0])

    stopping_criteria = StoppingCriteriaList([RepeatCharBlockStoppingCriteria(tokenizer, prompt_length, block_size=50)])
    
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,  # 只生成思考内容，token数可适当调小
        stopping_criteria=stopping_criteria,
    )

    logging.info(f"Flag: {stopping_criteria[0].flag}")
    if stopping_criteria[0].flag:
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        thinking_content = tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
        
        # 拼接 </think>，准备生成最终答案
        if thinking_language == "auto":
            extract_lang = extract_lang_from_thinking_content(thinking_content)
            if extract_lang is None:
                new_text = text + thinking_content + f"\n</think>"
            else:
                new_text = text + thinking_content + f"\n<{extract_lang}_end>\n</think>"
        else:
            new_text = text + thinking_content + f"\n<{thinking_language}_end>\n</think>"
        model_inputs2 = tokenizer([new_text], return_tensors="pt").to(model.device)
        generated_ids2 = model.generate(
            **model_inputs2,
            max_new_tokens=4096,  # 只生成答案部分
        )
        output_ids2 = generated_ids2[0][len(model_inputs2.input_ids[0]):].tolist()
        content = tokenizer.decode(output_ids2, skip_special_tokens=True).strip("\n")
        if thinking_language == "auto":
            if extract_lang is None:
                thinking_content = thinking_content + f"\n</think>"
            else:
                thinking_content = thinking_content + f"\n<{extract_lang}_end>\n</think>"
        else:
            thinking_content = thinking_content + f"\n<{thinking_language}_end>\n</think>"
    else:
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

        # parsing thinking content
        try:
            token_id = tokenizer.convert_tokens_to_ids("</think>")
            # print(222, token_id)
            # rindex finding token_id (</think>)
            index = len(output_ids) - output_ids[::-1].index(token_id)
        except ValueError:
            index = 0

        thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

    return thinking_content, content, stopping_criteria[0].flag


def generate_vanilla(model, tokenizer, text, max_new_tokens=32768):
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    prompt_length = len(model_inputs.input_ids[0])
    stopping_criteria = StoppingCriteriaList([RepeatCharBlockStoppingCriteria(tokenizer, prompt_length, block_size=50)])

    # conduct text completion
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        stopping_criteria=stopping_criteria,
    )
    
    logging.info(f"Flag: {stopping_criteria[0].flag}")
    if stopping_criteria[0].flag:
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        thinking_content = tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
        
        # 拼接 </think>，准备生成最终答案
        new_text = text + thinking_content + f"\n</think>"

        model_inputs2 = tokenizer([new_text], return_tensors="pt").to(model.device)
        generated_ids2 = model.generate(
            **model_inputs2,
            max_new_tokens=4096,  # 只生成答案部分
        )
        output_ids2 = generated_ids2[0][len(model_inputs2.input_ids[0]):].tolist()
        content = tokenizer.decode(output_ids2, skip_special_tokens=True).strip("\n")
        thinking_content = thinking_content + f"\n</think>"

    else:
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

        # parsing thinking content
        try:
            token_id = tokenizer.convert_tokens_to_ids("</think>")
            # print(222, token_id)
            # rindex finding token_id (</think>)
            index = len(output_ids) - output_ids[::-1].index(token_id)
        except ValueError:
            index = 0

        thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

    return thinking_content, content, stopping_criteria[0].flag