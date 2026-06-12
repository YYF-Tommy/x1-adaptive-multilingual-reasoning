from transformers import StoppingCriteria, StoppingCriteriaList
import logging
import re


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


def translate_non_think(model, tokenizer, text, max_new_tokens=32768):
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

    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

    # parsing thinking content
    try:
        token_id = tokenizer.convert_tokens_to_ids("</think>")
        # print(222, token_id)
        # rindex finding token_id (</think>)
        index = len(output_ids) - output_ids[::-1].index(token_id)
    except ValueError:
        index = 0

    print(111, tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n"))

    thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

    return thinking_content, content