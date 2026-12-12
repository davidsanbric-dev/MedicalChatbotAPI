"""Settings from environment variables (or a local .env file)."""

import os

from dotenv import load_dotenv

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# --- Database ---
DATABASE_URL = os.getenv("DATABASE_URL")

# --- Generation, for every provider ---
# 0 makes the model pick its most likely next word: answers keep closer to the passages, and
# evaluation runs repeat. Unset, OpenRouter samples at 1.0 and Gemini at 0.7.
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# --- Gemini (fallback provider) ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
# Tokens Gemini may spend thinking before it answers; 0 turns thinking off, like OpenRouter's
# "none" below: the passages already hold the answer, and the fallback stays as quick.
GEMINI_THINKING_BUDGET = int(os.getenv("GEMINI_THINKING_BUDGET", "0"))

# --- OpenRouter (default/primary provider, OpenAI-compatible) ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")
# How long the model thinks before answering: none | minimal | low | medium | high.
# "none" makes a chat turn ~3 s instead of 7-14 s; the passages already hold the answer.
OPENROUTER_REASONING_EFFORT = os.getenv("OPENROUTER_REASONING_EFFORT", "none")

# --- Rate limiting (chat endpoints; 0 disables a limit) ---
# Per client, so one visitor can't use up the LLM quota...
CHAT_RATE_LIMIT_PER_MINUTE = int(os.getenv("CHAT_RATE_LIMIT_PER_MINUTE", "6"))
CHAT_RATE_LIMIT_PER_DAY = int(os.getenv("CHAT_RATE_LIMIT_PER_DAY", "60"))
# ...and across all clients, which bounds spend even if clients rotate IPs.
CHAT_GLOBAL_LIMIT_PER_DAY = int(os.getenv("CHAT_GLOBAL_LIMIT_PER_DAY", "500"))
# How many reverse proxies in front of the API append to X-Forwarded-For.
# 0 keys clients by the direct peer address (safe, but behind a proxy every
# visitor then shares one bucket). See README "Rate limiting behind proxies".
TRUSTED_PROXY_HOPS = int(os.getenv("TRUSTED_PROXY_HOPS", "0"))
