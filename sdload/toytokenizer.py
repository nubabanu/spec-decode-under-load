# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""A tokenizer for the dry run: the bytes of the prompt text are the token ids.

It has the two methods the workload builder calls on a Hugging Face tokenizer,
so the dry run sends token-id prompts exactly like the GPU run does.
"""

from sdload.workloads import qwen3_chat


class ToyTokenizer:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        if tokenize or not add_generation_prompt or enable_thinking:
            raise ValueError("ToyTokenizer supports only untokenized generation prompts with thinking disabled")
        return qwen3_chat(messages)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        if add_special_tokens:
            raise ValueError("ToyTokenizer expects special tokens already rendered in text")
        return {"input_ids": list(text.encode("utf-8"))}
