"""A tokenizer for the dry run: the bytes of the prompt text are the token ids.

It has the two methods the workload builder calls on a Hugging Face tokenizer,
so the dry run sends token-id prompts exactly like the GPU run does.
"""

from sdload.workloads import qwen3_chat


class ToyTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return qwen3_chat(messages)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode("utf-8"))}
