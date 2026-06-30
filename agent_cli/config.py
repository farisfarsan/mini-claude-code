import os
import tiktoken

SESSIONS_DIR = "sessions"
WORKSPACE = os.path.abspath("workspace")

# Model choice and pricing now live per-provider in agent_cli/llm.py.
# o200k_base is a reasonable token estimate across providers (Grok uses its own
# tokenizer, so its counts/costs here are approximate).
encoding = tiktoken.get_encoding("o200k_base")

# kept low so compaction fires in practice; the model itself supports 128k
CONTEXT_LIMIT = 8000
COMPACT_THRESHOLD = 0.80

MAX_TOOL_RESULT_CHARS = 5000
