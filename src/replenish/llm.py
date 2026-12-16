"""Provider-neutral chat interface + Gemini implementation (+ a scripted fake for tests).

The agent code only talks to `ChatSession` (send_user / send_tool_results). Swapping Gemini for
another provider means writing one new session class - nothing else changes.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol


@dataclass
class ToolCall:
    id: str | None
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


@dataclass
class UsageStats:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    retries: int = 0

    def add(self, r: LLMResponse) -> None:
        self.calls += 1
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens
        self.latency_s += r.latency_s

    def as_dict(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "latency_s": round(self.latency_s, 2), "retries": self.retries}


class ChatSession(Protocol):
    def send_user(self, text: str) -> LLMResponse: ...
    def send_tool_results(self, results: list[tuple[ToolCall, dict]]) -> LLMResponse: ...


class LLM(Protocol):
    usage: UsageStats
    def start_chat(self, system: str, tools: list[dict]) -> ChatSession: ...
    def generate_json(self, system: str, prompt: str) -> dict: ...


# ====================================================================== Gemini
class GeminiLLM:
    """Gemini via the official `google-genai` SDK. Reads GEMINI_API_KEY (or GOOGLE_API_KEY)."""

    def __init__(self, model: str | None = None, temperature: float = 0.2,
                 min_interval_s: float | None = None, max_retries: int = 6):
        from google import genai  # imported lazily so tests run without the SDK/key

        self.genai = genai
        self.client = genai.Client()
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.temperature = temperature
        self.min_interval_s = float(os.getenv("GEMINI_MIN_INTERVAL_S", min_interval_s if min_interval_s is not None else 4.0))
        self.max_retries = max_retries
        self.usage = UsageStats()
        self._last_call = 0.0

    def _generate(self, contents, config) -> tuple[object, float]:
        from google.genai import errors

        for attempt in range(self.max_retries + 1):
            wait = self.min_interval_s - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            t0 = time.time()
            self._last_call = t0
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                return resp, time.time() - t0
            except (errors.ClientError, errors.ServerError) as e:
                code = getattr(e, "code", None)
                if (code == 429 or (code and code >= 500)) and attempt < self.max_retries:
                    self.usage.retries += 1
                    time.sleep(min(90, 10 * 2 ** attempt))  # free tier: back off generously
                    continue
                raise
        raise RuntimeError("unreachable")

    def start_chat(self, system: str, tools: list[dict]) -> "GeminiChat":
        return GeminiChat(self, system, tools)

    def generate_json(self, system: str, prompt: str) -> dict:
        from google.genai import types

        config = types.GenerateContentConfig(system_instruction=system, temperature=self.temperature,
                                             response_mime_type="application/json")
        resp, lat = self._generate([types.Content(role="user", parts=[types.Part.from_text(text=prompt)])], config)
        r = _to_response(resp, lat)
        self.usage.add(r)
        try:
            return json.loads(r.text)
        except json.JSONDecodeError:
            return {}


def _to_response(resp, latency: float) -> LLMResponse:
    calls = [ToolCall(getattr(fc, "id", None), fc.name, dict(fc.args or {})) for fc in (resp.function_calls or [])]
    try:
        text = resp.text or ""
    except Exception:  # text accessor can raise when only function calls are present
        text = ""
    um = resp.usage_metadata
    return LLMResponse(text=text, tool_calls=calls,
                       input_tokens=(um.prompt_token_count or 0) if um else 0,
                       output_tokens=((um.candidates_token_count or 0) + (um.thoughts_token_count or 0)) if um else 0,
                       latency_s=latency)


class GeminiChat:
    def __init__(self, llm: GeminiLLM, system: str, tools: list[dict]):
        from google.genai import types

        self.llm, self.types = llm, types
        decls = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                           parameters_json_schema=t["parameters"])
                 if t["parameters"].get("properties") else
                 types.FunctionDeclaration(name=t["name"], description=t["description"])
                 for t in tools]
        self.config = types.GenerateContentConfig(
            system_instruction=system, temperature=llm.temperature,
            tools=[types.Tool(function_declarations=decls)] if decls else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        self.contents: list = []

    def _call(self) -> LLMResponse:
        resp, lat = self.llm._generate(self.contents, self.config)
        if resp.candidates and resp.candidates[0].content:
            self.contents.append(resp.candidates[0].content)  # keep model turn verbatim (incl. thought signatures)
        r = _to_response(resp, lat)
        self.llm.usage.add(r)
        return r

    def send_user(self, text: str) -> LLMResponse:
        self.contents.append(self.types.Content(role="user", parts=[self.types.Part.from_text(text=text)]))
        return self._call()

    def send_tool_results(self, results: list[tuple[ToolCall, dict]]) -> LLMResponse:
        parts = [self.types.Part.from_function_response(name=c.name, response={"result": r}, id=c.id)
                 for c, r in results]
        self.contents.append(self.types.Content(role="user", parts=parts))
        return self._call()


# ====================================================================== fake (tests / offline demo)
class ScriptedLLM:
    """Deterministic stand-in used ONLY in tests. `policy(history) -> LLMResponse`."""

    def __init__(self, policy: Callable[[list], LLMResponse], reflect: Callable[[str], dict] | None = None):
        self.policy = policy
        self.reflect = reflect or (lambda prompt: {"lessons": []})
        self.usage = UsageStats()

    def start_chat(self, system: str, tools: list[dict]) -> "ScriptedChat":
        return ScriptedChat(self, system)

    def generate_json(self, system: str, prompt: str) -> dict:
        self.usage.calls += 1
        return self.reflect(prompt)


class ScriptedChat:
    def __init__(self, llm: ScriptedLLM, system: str):
        self.llm, self.system, self.history = llm, system, []

    def _step(self) -> LLMResponse:
        r = self.llm.policy(self.history)
        self.llm.usage.add(r)
        self.history.append(("model", r))
        return r

    def send_user(self, text: str) -> LLMResponse:
        self.history.append(("user", text))
        return self._step()

    def send_tool_results(self, results):
        self.history.append(("tools", results))
        return self._step()
