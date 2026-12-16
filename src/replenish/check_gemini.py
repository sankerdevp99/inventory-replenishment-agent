"""Quick setup check: is the API key visible, which models can it use, does tool calling work?

    python -m replenish.check_gemini
"""
from __future__ import annotations

import os
import sys


def main() -> None:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        sys.exit("GEMINI_API_KEY is not set. See README > Setup.")
    from google import genai

    client = genai.Client()
    names = [m.name for m in client.models.list() if "flash" in m.name or "pro" in m.name]
    print("Models available to this key (flash/pro):")
    for n in names[:20]:
        print("  ", n)

    from .llm import GeminiLLM
    from .tools import TOOL_SCHEMAS

    llm = GeminiLLM()
    chat = llm.start_chat("You are a test. Call get_upcoming_events, then say OK.", TOOL_SCHEMAS)
    r = chat.send_user("go")
    print(f"\nModel {llm.model}: tool calls = {[c.name for c in r.tool_calls]}, text = {r.text!r}")
    print("Setup OK" if r.tool_calls else "Model answered without calling a tool - check model id (GEMINI_MODEL).")


if __name__ == "__main__":
    main()
