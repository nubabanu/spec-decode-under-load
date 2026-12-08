# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Every fixed choice of the benchmark, in one place.

Model revisions are commits of the model repositories on Hugging Face.
They were read from the Hugging Face API on 28 November 2026.
"""

# The serving engine. One version for the whole run.
VLLM_VERSION = "0.33.0"

# The target model and its FP8 copy made by the Qwen team.
TARGET = {"id": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218"}
TARGET_FP8 = {"id": "Qwen/Qwen3-8B-FP8", "revision": "220b46e3b2180893580a4454f21f22d3ebb187d3"}

# A small model of the same family. Same tokenizer files and the same vocab_size (151936).
DRAFT = {"id": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca"}

# A public EAGLE-3 head for Qwen3-8B. Apache-2.0, not gated. Trained with thinking off.
EAGLE3 = {"id": "RedHatAI/Qwen3-8B-speculator.eagle3", "revision": "08610ffa01dd9f16731fe8f627b85905b6aa51c4"}

# Optional and gated: Llama 3.1 needs a licence click on Hugging Face and a token on the VM.
LLAMA_TARGET = {"id": "meta-llama/Llama-3.1-8B-Instruct", "revision": "0e9e39f249a16976918f6564b8830bc894c89659"}
# Two EAGLE-3 heads for the same target: one trained with LK losses, one with the original EAGLE-3 recipe.
LLAMA_HEAD_LK = {"id": "nebius/EAGLE3-Llama-3.1-8B-Instruct", "revision": "debc7c5b3743475f52d5526facc19917d653d5d4"}
LLAMA_HEAD_EAGLE3 = {
    "id": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
    "revision": "ada412b672e293d682423de84a095447bf38a637",
}

# Data. Spider comes from the same file as in sql-under-compression.
SPIDER_REPO = "xlangai/spider"
SPIDER_REVISION = "6232cc3fad6d54c62b3ba23a364083a98ff36a17"
SPIDER_FILE = "data/spider.zip"
SPIDER_SHA256 = "5ddff97bb1d421282c593e8d30ce0ce107270f4dd4a21d60eba4bf287d5956b1"

MTBENCH_URL = (
    "https://raw.githubusercontent.com/lm-sys/FastChat/"
    "587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data/mt_bench/question.jsonl"
)
MTBENCH_SHA256 = "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7"

# How every request is decoded. Greedy: the most likely token every time.
TEMPERATURE = 0.0
SEED = 0
SPIDER_MAX_TOKENS = 256
CHAT_MAX_TOKENS = 512

# Load levels: how many requests are in flight at the same time.
CONCURRENCIES = [1, 8, 32, 128]
# At a high load a run needs enough requests to stay at that load for a while.
# A workload with fewer prompts than this many times the concurrency is sent again.
MIN_REQUESTS_PER_SLOT = 3

# Draft length for the main matrix. The EAGLE-3 head was trained for 3.
NUM_SPECULATIVE_TOKENS = 3
NGRAM_LOOKUP_MAX = 4
NGRAM_LOOKUP_MIN = 2

# Server settings shared by every configuration.
PORT = 8000
MAX_MODEL_LEN = 8192
GPU_MEMORY_UTILIZATION = 0.90
MAX_NUM_SEQS = 256
# Tokens per engine step. Set for every configuration, so that vLLM does not pick another
# default when speculation is on (it does so on a CPU and warns about it).
MAX_NUM_BATCHED_TOKENS = 8192
SERVED_MODEL_NAME = "target"

# Qwen3 ends a turn with <|im_end|>. <|endoftext|> is its padding and document end.
QWEN3_STOP_TOKEN_IDS = [151645, 151643]
# Llama 3.1 ends a turn with <|eot_id|>, a message with <|eom_id|>, a text with <|end_of_text|>.
LLAMA_STOP_TOKEN_IDS = [128009, 128008, 128001]

SPIDER_SYSTEM = "You are an SQLite expert. Answer with one SQLite query and nothing else."
