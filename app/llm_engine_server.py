"""HTTP-forwarding LLM engine that proxies all requests to a `llama-server`
sidecar. PoC for the v2 -> llama-server migration: agent_server's API surface
(REST + Socket.IO) and clients (noted backend, etc.) stay unchanged; the
LLM call internally forwards over HTTP instead of running through the
in-process `Llama()` instance.

Wired in by `main.build_engine_or_raise()` when env var `LLAMA_SERVER_URL`
is set. When unset, the factory keeps building `LlamaCppEngine` as before,
so this module is purely additive — disabling forwarding restores prior
behaviour for instant rollback.

Per session memory `feedback_async_proxy_no_sync_io.md` and
`feedback_no_localhost_loopback_in_async_handler.md`:
- The Socket.IO chat path (`generate_stream`) is async and uses
  `httpx.AsyncClient` so it never blocks the event loop.
- The OpenAI REST path calls `engine.llm.create_chat_completion(...)` from
  inside `loop.run_in_executor(...)` — that runs in a worker thread, so the
  proxy's sync `httpx.Client` is safe there.

Thinking-stream rewrite:
  llama-server's peg-gemma4 chat template extracts Gemma's thinking phase
  into `delta.reasoning_content`, while noted's existing UI parser only
  recognises thinking when it appears inline as `<think>...</think>` text
  in `delta.content` (matches v1's llama-cpp-python output). To keep the
  noted UI working without rebuilding the noted backend, the streaming
  paths here splice `reasoning_content` chunks back into `content` chunks
  wrapped in `<think>...</think>` tags. Temporary translator until noted's
  UI learns to render `reasoning_content` natively (deferred — Launchpad
  outage blocks noted backend rebuild).

  TODO: remove `_ThinkingSplice` after Phase 6 of the migration plan
  (noted UI updated to render `reasoning_content` natively). Alternatively,
  test llama-server's `--reasoning-format none` flag — if it forces all
  reasoning into `content`, the splice is no longer needed even in the
  current shape. See migration plan Phase 3 / `feedback_llama_server_forwarding_poc_validated`.
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Iterator, List, Optional, Union

import httpx


# Feature flag — server-side voice injection fallback (Option 3 / Path C).
# When enabled, _stream_iter watches for `<voice>` in streamed content; if the
# model finishes a turn without emitting a voice block AND there is visible
# answer content to summarise, a focused secondary llama-server call generates
# a 1-2 sentence spoken summary which is wrapped in <voice>...</voice> and
# injected into the stream just before [DONE]. Default OFF so behaviour is
# byte-identical to today; flip to "true" via env var to enable.
# See: project_voice_injection_fallback.md
_FORCE_VOICE_INJECTION = os.environ.get("FORCE_VOICE_INJECTION", "false").lower() == "true"


# Defensive cap on `<voice>...</voice>` body length. The voice block is
# specced as a 1-2 sentence spoken recap (≤ ~280 chars). When Gemma forgets
# to emit `</voice>` before launching into the answer body (observed turn
# z9b0pk), the noted frontend's streaming parser stays in voice mode for
# the rest of the stream — it appends every chunk to _voiceBuffer and emits
# nothing as answer text. End result: TTS never fires, the body never
# renders, the user sees a blank message. _stream_iter watches the
# post-`</think>` portion of the spliced output; once ≥ this many chars
# have streamed after a `<voice>` opener with no `</voice>` in between,
# it injects a synthetic `</voice>\n` chunk to force the frontend out of
# voice mode. The overflow that follows is then BUFFERED (not streamed as
# answer): if the model's real `</voice>` arrives it was just a long voice
# (e.g. a verbose model that obeys "1-3 sentences" but writes long ones)
# -> discard the overflow and resume the answer after the closer; if the
# stream ends with no `</voice>` it was a genuine forgotten-closer -> flush
# the buffer as the answer. Raised 600 -> 1000 so legitimate 1-3 sentence
# voices from verbose models aren't force-split. Unconditional (not
# flag-gated): the bug exists regardless of FORCE_VOICE_INJECTION.
_VOICE_RUNAWAY_CAP = 1000


# Matches a single <think>...</think> block (non-greedy across newlines)
# plus any trailing whitespace, so stripped messages don't end up with
# orphan blank lines. Used to enforce Google's Gemma 4 multi-turn rule:
# "only keep the final visible answer in chat history. Do not feed prior
# thought blocks back into the next turn." (Unsloth Gemma 4 docs.)
#
# noted's own pipeline already strips <think> before persisting to memory,
# so this is a defensive single-pass safety net — keeps history clean if
# any other client forwards unstripped reasoning.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _strip_assistant_thinking(content: Any) -> Any:
    """Remove <think>...</think> blocks from a message's `content` field.
    Returns the value unchanged if it isn't a string (multimodal content
    arrays are passed through)."""
    if not isinstance(content, str):
        return content
    stripped = _THINK_BLOCK_RE.sub("", content)
    return stripped.strip() if stripped != content else content


def _expand_tool_call_arguments(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert assistant.tool_calls[].function.arguments from JSON string
    (OpenAI standard, what noted/openai-clients send) to a dict, in-place
    on a shallow copy of each message. The asf0 Gemma 4 chat template's
    rendering branches at chat_template_gemma-4.jinja:246-255 — only the
    `is mapping` branch produces the native `{key:<|"|>value<|"|>,...}`
    pipe-marker format Gemma was trained on. The `is string` branch emits
    the literal arguments string inside outer braces, producing
    `{{"key": "value"}}` (double-braced JSON) which is off-distribution.

    Bad arguments JSON is left as-is (the model's own emitted shape; if
    Gemma can't parse its prior call we let llama-server's parser cope or
    not — a malformed call shouldn't cascade into a forwarding crash)."""
    out: List[Dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            out.append(msg)
            continue
        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            out.append(msg)
            continue
        new_tool_calls = []
        mutated = False
        for tc in tool_calls:
            if not isinstance(tc, dict):
                new_tool_calls.append(tc)
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                new_tool_calls.append(tc)
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    parsed = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, dict):
                    new_fn = {**fn, "arguments": parsed}
                    new_tool_calls.append({**tc, "function": new_fn})
                    mutated = True
                    continue
            new_tool_calls.append(tc)
        if mutated:
            out.append({**msg, "tool_calls": new_tool_calls})
        else:
            out.append(msg)
    return out


def _strip_history_thinking(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per Google's Gemma 4 multi-turn rule, strip the model's prior
    thoughts before re-feeding history to the model. The exception (also
    from the spec) is "if a single model turn involves function or tool
    calls, thoughts must NOT be removed between the function calls" — so
    we leave the CURRENT turn untouched.

    Heuristic for "current turn": everything from the last user message
    onward. Any assistant message BEFORE the last user message belongs
    to a prior turn; strip its <think>...</think> blocks. Assistant
    messages after the last user message are part of the in-flight
    tool-calling sequence; leave their content alone.
    """
    last_user_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            last_user_idx = i
            break
    if last_user_idx <= 0:
        return messages  # No prior turns to strip
    out: List[Dict[str, Any]] = []
    for i, msg in enumerate(messages):
        if i < last_user_idx and msg.get("role") in ("assistant", "model"):
            new_content = _strip_assistant_thinking(msg.get("content"))
            if new_content is not msg.get("content"):
                msg = {**msg, "content": new_content}
        out.append(msg)
    return out

from app.llm_engine import LLMEngine


# ---------------------------------------------------------------------------
# Thinking-tag splice helper. Stateful per-stream — caller creates one and
# feeds each chunk's delta dict to it; gets back the translated string to
# emit as the next content delta (or None to skip).
# ---------------------------------------------------------------------------
class _ThinkingSplice:
	"""Stateful translator: maps `reasoning_content` chunks back into
	`<think>...</think>`-wrapped `content` chunks for legacy parsers."""

	def __init__(self, inline: bool = True) -> None:
		# inline False: a client that asked for the reasoning in its own field (request `reasoning_format`, see
		# openai_compat.ChatCompletionRequest): feed() returns the answer text only and the reasoning is taken with
		# take_reasoning(), never wrapped in <think> tags - its <voice> and Granite's <response> stripping kept.
		self._inline = inline
		self._reasoning = ""
		# State machine: 'NEUTRAL' -> 'THINKING' -> 'CONTENT'
		self._state = "NEUTRAL"
		# Held-back tail for boundary-safe stripping of Granite's
		# <response>/</response> answer wrapper (see _strip_resp). Granite in
		# reasoning mode emits <think>..</think><response>answer</response>;
		# llama.cpp extracts the think to reasoning_content but leaves the
		# <response> wrapper in content. These are Granite control tokens no
		# other family emits, so stripping them unconditionally is a no-op for
		# gemma/qwen/smollm (avoids threading per-request family through here).
		self._carry = ""
		# Separate boundary carry for the REASONING channel: strips any
		# <voice>/</voice> a model writes INSIDE its reasoning (e.g. gemma E2B
		# planning "lead with the voice block"). Folded into <think> unstripped,
		# that creates a duplicate voice block downstream. Own carry so the
		# reasoning and content channels never share held-back state.
		self._rc_carry = ""

	def _strip_tags_boundary(self, text: str, tags, carry_attr: str) -> str:
		"""Remove complete occurrences of `tags` from a streamed fragment;
		hold back a trailing partial that may be a tag split across chunk
		boundaries. `carry_attr` names the per-channel carry attribute so the
		reasoning and content channels each keep their own held-back tail."""
		buf = getattr(self, carry_attr) + text
		for tag in tags:
			buf = buf.replace(tag, "")
		hold = 0
		for tag in tags:
			for k in range(min(len(tag) - 1, len(buf)), 0, -1):
				if buf.endswith(tag[:k]):
					hold = max(hold, k)
					break
		if hold:
			setattr(self, carry_attr, buf[-hold:])
			return buf[:-hold]
		setattr(self, carry_attr, "")
		return buf

	def _strip_resp(self, text: str) -> str:
		"""Remove complete <response>/</response> tags from a streamed content
		fragment (Granite's answer wrapper)."""
		return self._strip_tags_boundary(text, ("</response>", "<response>"), "_carry")

	def feed(self, delta: Dict[str, Any]) -> str:
		"""Return the text to emit as `delta.content` for this chunk.
		Empty string if there's nothing user-visible in this chunk
		(e.g., tool_calls-only chunk, role-only chunk)."""
		rc = delta.get("reasoning_content") or ""
		ct = delta.get("content") or ""
		if not rc and not ct:
			return ""
		out = ""
		# Reasoning text first (chunks usually carry one or the other,
		# but handle both-in-one-chunk just in case).
		if rc:
			# Strip <voice>/</voice> the model wrote inside its reasoning so it
			# can't become a duplicate voice block when folded into <think>.
			rc = self._strip_tags_boundary(rc, ("</voice>", "<voice>"), "_rc_carry")
			if not self._inline:
				self._reasoning += rc
			elif self._state == "NEUTRAL":
				out += "<think>" + rc
				self._state = "THINKING"
			else:
				out += rc
		if ct:
			# Reasoning is done; flush any held reasoning-tag partial as text.
			if self._rc_carry:
				if self._inline:
					out += self._rc_carry
				else:
					self._reasoning += self._rc_carry
				self._rc_carry = ""
			if self._state == "THINKING":
				out += "</think>"
			self._state = "CONTENT"
			out += self._strip_resp(ct)
		return out

	def take_reasoning(self) -> str:
		"""The reasoning fed since the last call (inline False only; always empty inline)."""
		out, self._reasoning = self._reasoning, ""
		return out

	def finalise(self) -> str:
		"""Call when the stream ends. Closes `<think>` if left open and
		flushes any held-back <response>-strip tail."""
		out = ""
		# Flush any held reasoning-tag partial (stream ended mid-reasoning).
		if self._rc_carry:
			if self._inline:
				out += self._rc_carry
			else:
				self._reasoning += self._rc_carry
			self._rc_carry = ""
		if self._state == "THINKING":
			self._state = "CONTENT"
			out += "</think>"
		if self._carry:
			tail, self._carry = self._carry, ""
			for tag in ("</response>", "<response>"):
				tail = tail.replace(tag, "")
			out += tail
		return out


# ---------------------------------------------------------------------------
# Sync proxy — exposed as `engine.llm` so openai_compat.py works unchanged
# ---------------------------------------------------------------------------
class _LlamaServerProxy:
	"""Mimics the subset of `llama_cpp.Llama` that agent_server's OpenAI REST
	path calls. Specifically:
	  - `create_chat_completion(messages=..., stream=..., **kwargs)` (sync)
	  - `set_cache(...)`  -> no-op (llama-server has its own prompt cache)

	Called from inside `loop.run_in_executor(...)` so sync HTTP is fine.
	"""

	def __init__(self, base_url: str, default_model: Optional[str] = None, request_timeout_s: float = 600.0, model_family: str = "gemma") -> None:
		self._base_url = base_url.rstrip("/")
		# NO 'gemma-4' fallback: the active model_id MUST be passed in. A
		# missing model is a bug — it would silently forward 'gemma-4' and
		# load the wrong 5GB model. Fail loudly so the caller gets fixed.
		if not default_model:
			raise ValueError("_LlamaServerProxy: default_model (active model_id) is required; refusing silent gemma-4 fallback")
		self._default_model = default_model
		self._timeout = request_timeout_s
		# Gates model-specific request rewriting. Only "gemma" needs the
		# tool-call argument expansion below; other families use the
		# OpenAI-standard string form their chat templates expect.
		self._model_family = (model_family or "gemma").strip().lower()

	def set_cache(self, *_args, **_kwargs) -> None:
		# No-op: llama-server manages its own prompt cache and slot reuse.
		return None

	def create_chat_completion(
		self,
		*,
		messages,
		stream: bool = False,
		**kwargs,
	) -> Union[Dict[str, Any], Iterator[Dict[str, Any]]]:
		# Strip prior-turn thinking so the model never sees its own past
		# thoughts in multi-turn history. Google/Unsloth: "only keep the
		# final visible answer in chat history." Without this, Gemma's
		# round-N+1 prompt contains the round-N <think>...</think> block,
		# which corrupts channel boundaries and produces the
		# "answer-inside-thinking" bug we hit. noted strips before
		# persisting; this is the defensive safety net.
		messages = _strip_history_thinking(list(messages))
		# Convert assistant.tool_calls[].function.arguments from JSON string
		# (OpenAI standard) to dict so the asf0 chat template renders them
		# in Gemma's NATIVE pipe-marker format `{key:<|"|>value<|"|>,...}`
		# instead of the string-fallback `{{"key": "value"}}` (double-braced
		# JSON). The string-fallback is off-distribution for Gemma — the
		# model fails to recognize its own prior tool calls in history and
		# loops calling the same tool repeatedly. Template branching at
		# chat_template_gemma-4.jinja:245-256.
		#
		# GEMMA-ONLY: Qwen/Phi use ChatML/standard tool rendering whose
		# templates expect the OpenAI string form; expanding to a dict there
		# would be off-distribution for them. Gate on the active family.
		if self._model_family == "gemma":
			messages = _expand_tool_call_arguments(messages)
		payload: Dict[str, Any] = {"messages": messages, "stream": bool(stream), **kwargs}
		# Set model field so router-mode llama-server can route the request.
		# kwargs may already contain a model name (preset overrides etc.) —
		# don't clobber that.
		payload.setdefault("model", self._default_model)
		url = f"{self._base_url}/v1/chat/completions"
		if stream:
			return self._stream_iter(url, payload)
		# Non-streaming: one-shot request, return parsed dict. Splice
		# reasoning_content into content with <think>...</think> tags so the
		# response shape matches what noted (and other clients on legacy
		# parsers) expect.
		# Retry transient llama-server failures: when the router evicts/loads
		# a model under --models-max, an in-flight request can hit a
		# cancelled connection or a 5xx while the model reloads. Retrying
		# after a short pause hits the now-resident model. This is what was
		# silently turning the CV judge's score into 0% under model churn.
		data = self._post_json_with_retry(url, payload)
		self._splice_nonstreaming(data, separate=bool(payload.get("reasoning_format")))
		return data

	def _post_json_with_retry(self, url: str, payload: Dict[str, Any], attempts: int = 3, backoff_s: float = 1.5) -> Dict[str, Any]:
		"""Non-streaming POST + JSON parse, retrying transient llama-server
		failures (transport errors / 5xx) that occur when the router is
		loading or evicting a model. 4xx (client error) is NOT retried.
		Re-raises the last error after `attempts` exhausted."""
		import time as _time
		last_err: Optional[Exception] = None
		for i in range(attempts):
			try:
				_t = _time.monotonic()
				with httpx.Client(timeout=self._timeout) as client:
					_tc = _time.monotonic()
					r = client.post(url, json=payload)
					_tp = _time.monotonic()
				print(f"[POSTT] client_create={_tc-_t:.2f}s post={_tp-_tc:.2f}s "
				      f"json={_time.monotonic()-_tp:.2f}s status={r.status_code}", flush=True)
				if r.status_code < 400:
					return r.json()
				if r.status_code < 500:
					r.raise_for_status()  # 4xx: client error, surface immediately
				last_err = httpx.HTTPStatusError(
					f"llama-server {r.status_code}", request=r.request, response=r)
			except httpx.TransportError as e:
				last_err = e
			if i < attempts - 1:
				print(f"[LLM_RETRY] transient llama-server error "
				      f"(attempt {i+1}/{attempts}): {last_err!r}", flush=True)
				_time.sleep(backoff_s)
		assert last_err is not None
		raise last_err

	def _splice_nonstreaming(self, data: Dict[str, Any], separate: bool = False) -> None:
		"""For non-streaming responses, fold reasoning_content into content
		with <think>...</think> wrapping, and strip Granite's <response>
		answer-wrapper (a no-op for families that don't emit it). Mutates
		`data` in place."""
		for choice in (data.get("choices") or []):
			msg = choice.get("message") or {}
			rc = msg.get("reasoning_content") or ""
			ct = msg.get("content") or ""
			if isinstance(ct, str) and ("<response>" in ct or "</response>" in ct):
				ct = ct.replace("<response>", "").replace("</response>", "").strip()
			if rc:
				# Strip <voice>/</voice> the model wrote inside its reasoning so
				# folding it into <think> can't create a duplicate voice block.
				if isinstance(rc, str):
					rc = rc.replace("<voice>", "").replace("</voice>", "")
				if separate:                       # the client reads it from its own field (request reasoning_format)
					msg["reasoning_content"] = rc
					msg["content"] = ct
				else:
					msg["content"] = f"<think>{rc}</think>" + ct
					msg.pop("reasoning_content", None)
			elif ct != (msg.get("content") or ""):
				msg["content"] = ct

	def _stream_iter(self, url: str, payload: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
		"""Sync generator yielding parsed SSE chunks. The `with` blocks ensure
		the connection is closed when the generator is exhausted, closed by
		the caller, or garbage-collected mid-stream (e.g., on client cancel).
		Splices reasoning_content into <think>...</think>-wrapped content.

		When _FORCE_VOICE_INJECTION is enabled (env flag, default OFF), this
		also tracks whether a `<voice>` block was emitted by the model. If the
		stream ends without one AND visible content exists, fires a focused
		secondary llama-server call to generate a 1-2 sentence spoken summary
		and injects it as a synthetic <voice>...</voice> chunk before [DONE].
		See project_voice_injection_fallback.md for the full design rationale.
		"""
		# a client that asked for the reasoning in its own field gets it there (request reasoning_format), not spliced
		splice = _ThinkingSplice(inline=not payload.get("reasoning_format"))
		# Voice-injection state (only used when _FORCE_VOICE_INJECTION).
		spliced_content_buffer: List[str] = []  # all spliced output we emitted to client
		voice_seen = False
		tool_call_seen = False
		# Runaway-voice guard state (always on, regardless of flag — see
		# _VOICE_RUNAWAY_CAP comment). voice_runaway_truncated is one-shot
		# so we never inject more than one synthetic `</voice>`. After
		# truncation, suppress_next_close_voice strips the model's
		# eventual stray `</voice>` so the user doesn't see it as text.
		voice_runaway_truncated = False
		suppress_next_close_voice = False
		# After a runaway force-close, the model keeps emitting voice text.
		# Buffer it here instead of leaking it as answer; disambiguate at the
		# real </voice> (long voice -> discard) vs stream end (forgotten
		# closer -> the buffer WAS the answer -> flush).
		voice_overflow_buf: List[str] = []
		with httpx.Client(timeout=self._timeout) as client:
			with client.stream("POST", url, json=payload) as r:
				r.raise_for_status()
				for line in r.iter_lines():
					if not line.startswith("data: "):
						continue
					body = line[6:]
					if body.strip() == "[DONE]":
						# If <think> was left open by a stream that ended
						# without ever emitting content, close it now.
						tail = splice.finalise()
						reasoning_tail = splice.take_reasoning()
						if reasoning_tail:
							yield self._wrap_reasoning_chunk(reasoning_tail)
						if tail:
							spliced_content_buffer.append(tail)
							if "<voice>" in tail:
								voice_seen = True
							yield self._wrap_content_chunk(tail)
						# Forgotten-closer recovery: a runaway voice that never
						# closed means the buffered overflow was actually the
						# answer body — flush it so the answer isn't dropped.
						if suppress_next_close_voice and voice_overflow_buf:
							flushed = "".join(voice_overflow_buf)
							voice_overflow_buf = []
							suppress_next_close_voice = False
							spliced_content_buffer.append(flushed)
							yield self._wrap_content_chunk(flushed)
						# Voice-injection fallback: if the model never emitted
						# <voice>, generate a spoken summary now and inject it
						# before [DONE]. Strict zero-regression: any failure
						# silently falls back to today's behaviour (no voice).
						if _FORCE_VOICE_INJECTION and not voice_seen:
							injected = self._maybe_inject_voice_chunk(
								spliced_content_buffer, tool_call_seen, payload
							)
							if injected:
								yield injected
						return
					try:
						chunk = json.loads(body)
					except json.JSONDecodeError:
						continue
					choices = chunk.get("choices") or []
					if not choices:
						# Pass through (usage stats, etc.)
						yield chunk
						continue
					delta = choices[0].get("delta") or {}
					# Track tool_calls deltas (separate channel from content).
					if delta.get("tool_calls"):
						tool_call_seen = True
					# tool_calls-only chunks have no content/reasoning_content;
					# pass them through unmodified so noted's tool dispatcher
					# sees the standard OpenAI shape.
					if not (delta.get("content") or delta.get("reasoning_content")):
						yield chunk
						continue
					new_text = splice.feed(delta)
					reasoning = splice.take_reasoning()
					if reasoning:                  # its own field, as llama-server sent it (inline False only)
						yield self._wrap_reasoning_chunk(reasoning)
					if not new_text:
						# Nothing user-visible in this delta — skip it rather
						# than emit an empty chunk.
						continue
					# After a runaway force-close we injected </voice>. The model
					# is still emitting what it considers voice. Do NOT stream it
					# as answer (it would leak an over-long voice into the body):
					# buffer it. At the model's real </voice> it was just a long
					# voice -> drop the overflow and resume the answer after the
					# closer. If the stream ends with no </voice> (forgotten
					# closer) the [DONE] handler flushes the buffer as the answer.
					if suppress_next_close_voice:
						if "</voice>" in new_text:
							voice_overflow_buf = []
							suppress_next_close_voice = False
							new_text = new_text.split("</voice>", 1)[1]
							if not new_text:
								continue
							# fall through: emit the post-voice answer remainder
						else:
							voice_overflow_buf.append(new_text)
							continue
					# Track spliced content + voice presence for injection logic.
					# Substring check must span chunk boundaries — a single
					# delta can be smaller than the literal "<voice>" tag
					# (8 chars) when the model emits one or two characters
					# at a time. Joining the cumulative buffer is O(n) per
					# chunk but stays cheap in practice (~few thousand chars
					# per turn). Tail-only optimisation possible later.
					spliced_content_buffer.append(new_text)
					if not voice_seen and "<voice>" in "".join(spliced_content_buffer):
						voice_seen = True
					new_delta = {k: v for k, v in delta.items() if k != "reasoning_content"}
					new_delta["content"] = new_text
					new_choice = dict(choices[0])
					new_choice["delta"] = new_delta
					new_chunk = dict(chunk)
					new_chunk["choices"] = [new_choice]
					yield new_chunk
					# Runaway-voice detection. After every spliced chunk,
					# look at the post-`</think>` portion of cumulative
					# output. If a `<voice>` opener has been streaming for
					# ≥ _VOICE_RUNAWAY_CAP chars without a matching
					# `</voice>`, the model has forgotten the closer and
					# the frontend parser is now silently appending the
					# answer body into _voiceBuffer. Inject a synthetic
					# `</voice>\n` chunk so the frontend exits voice mode
					# and renders the rest as body. One-shot per stream.
					# `<voice>` inside `<think>` doesn't count — splice
					# wraps reasoning in `<think>...</think>`, so the
					# post-think split correctly skips it.
					if not voice_runaway_truncated:
						# Strip any COMPLETE `<think>...</think>` blocks
						# from the cumulative buffer to get the user-
						# visible content. The earlier approach of
						# `split("</think>")[-1]` was the source of the
						# runaway-voice intermittent failure: on
						# synthesis turns (round 2 after a tool call)
						# Gemma skips reasoning entirely, the splice
						# never emits `</think>`, so `split` returned
						# the whole buffer or an empty string depending
						# on the implementation — and the check missed
						# the very turns it was meant to protect.
						# Stripping COMPLETE blocks handles both with-
						# reasoning and no-reasoning turns uniformly.
						# Validated 2026-05-04 via Playwright probe.
						post_think = _THINK_BLOCK_RE.sub("", "".join(spliced_content_buffer))
						last_open = post_think.rfind("<voice>")
						if last_open >= 0:
							body_after_open = post_think[last_open + len("<voice>"):]
							if (
								"</voice>" not in body_after_open
								and len(body_after_open) >= _VOICE_RUNAWAY_CAP
							):
								voice_runaway_truncated = True
								suppress_next_close_voice = True
								print(
									f"[VOICE_RUNAWAY_TRUNCATED] "
									f"chars_after_open={len(body_after_open)}",
									flush=True,
								)
								synthetic_close = self._wrap_content_chunk("</voice>\n")
								spliced_content_buffer.append("</voice>\n")
								yield synthetic_close

	def _maybe_inject_voice_chunk(
		self,
		spliced_buffer: List[str],
		tool_call_seen: bool,
		original_payload: Dict[str, Any],
	) -> Optional[Dict[str, Any]]:
		"""Generate and wrap a voice block for injection.

		Called only when _FORCE_VOICE_INJECTION is enabled AND the model
		finished a stream without emitting <voice>. Returns a synthetic
		content chunk to yield before [DONE], or None if injection should
		be skipped (empty body, generation failed, etc.). NEVER raises —
		any failure logs and returns None so the stream completes cleanly.

		Logs every decision to stderr (visible in `docker logs agent_server`)
		per feedback_no_silent_degradation.md — injection MUST be observable.
		"""
		try:
			full_spliced = "".join(spliced_buffer)
			# Strip <think>...</think> blocks so we summarise visible content
			# only (reasoning isn't user-facing).
			visible = re.sub(r"<think>[\s\S]*?</think>\s*", "", full_spliced).strip()
			body_chars = len(visible)
			print(
				f"[VOICE_INJECTION_TRIGGERED] body_chars={body_chars} "
				f"has_tool_call={tool_call_seen}",
				flush=True,
			)
			if not visible:
				# Nothing to summarise. This includes tool-call rounds where
				# the model emitted only `<|tool_call>...<tool_call|>` markers
				# with no visible body — they have no answer to recap. Sending
				# an empty string to the secondary llama-server call produces
				# a meta-response like "Please provide the answer you would
				# like me to summarize" which then gets played as voice.
				# The synthesis round (after the tool result returns) is the
				# turn that needs voice injection, and it ALWAYS has visible
				# content. Gate purely on `visible`, not on tool_call_seen.
				print("[VOICE_INJECTION_RESULT] status=skip_empty_body", flush=True)
				return None
			voice_text = self._generate_voice_summary(visible, original_payload)
			if not voice_text:
				print("[VOICE_INJECTION_RESULT] status=empty_response", flush=True)
				return None
			# Wrap and emit. Leading newlines so the voice block is visually
			# separated from any answer-body content already streamed (the
			# frontend's <voice> parser doesn't care about whitespace).
			print(
				f"[VOICE_INJECTION_RESULT] status=success "
				f"generated_text={voice_text!r}",
				flush=True,
			)
			return self._wrap_content_chunk(f"\n<voice>{voice_text}</voice>")
		except Exception as e:
			print(f"[VOICE_INJECTION_RESULT] status=error err={e!r}", flush=True)
			return None

	def _generate_voice_summary(
		self,
		visible_content: str,
		original_payload: Dict[str, Any],
	) -> str:
		"""Fire a focused chat completion to llama-server asking for a 1-2
		sentence spoken summary of the given visible content. Used as the
		recovery path when the model skipped its <voice> block.

		Returns the cleaned voice text (no markup) or empty string on any
		failure. Hard read timeout (5s) caps worst-case latency added to
		the user's perceived turn end. Strips defensive markup the model
		might add (`<voice>`, surrounding quotes).
		"""
		# Truncate input to keep the focused call fast even for long answers.
		truncated = visible_content[:3000]
		messages = [
			{
				"role": "system",
				"content": (
					"You are a text-to-speech summarizer. Produce ONE to TWO "
					"short, natural-sounding sentences (max 280 characters total) "
					"that summarise the assistant's answer for spoken playback. "
					"Plain prose only — no markdown, no code, no lists, no "
					"citation tags, no quotation marks. Output ONLY the summary "
					"text — no <voice> tags, no labels, no explanation."
				),
			},
			{
				"role": "user",
				"content": (
					"Summarise the following answer in 1-2 spoken sentences for "
					f"text-to-speech:\n\n{truncated}"
				),
			},
		]
		payload = {
			"model": original_payload.get("model", self._default_model),
			"messages": messages,
			"stream": False,
			"temperature": 0.4,
			"max_tokens": 120,
			# Disable thinking on this focused secondary call. With reasoning
			# enabled, Gemma's reasoning_content channel consumes the entire
			# max_tokens budget before any visible content is emitted —
			# leaving an empty `content` field. We don't need reasoning for
			# a one-off voice summary; disabling it returns the full budget
			# to actual generation. Probed empirically 2026-05-04.
			"chat_template_kwargs": {"enable_thinking": False},
		}
		# Tight timeout so a hung secondary call can't stall the primary
		# stream's [DONE] indefinitely. 5s read covers normal generation
		# of ~100 tokens with healthy headroom on the local Gemma 4.
		timeout = httpx.Timeout(connect=2.0, read=5.0, write=2.0, pool=2.0)
		try:
			with httpx.Client(timeout=timeout) as client:
				r = client.post(f"{self._base_url}/v1/chat/completions", json=payload)
				r.raise_for_status()
				data = r.json()
			choices = data.get("choices") or []
			if not choices:
				return ""
			text = (choices[0].get("message", {}).get("content") or "").strip()
			# Defensive cleanup before wrapping in <voice>:
			#  - Inline <think> reasoning. Phi-style reasoning models emit a
			#    <think> block even though this call sets enable_thinking=false
			#    (their template ignores the kwarg, and llama.cpp can't extract
			#    it to reasoning_content — it isn't a template-declared region).
			#    Left in, it leaks into the spoken <voice> block and breaks the
			#    frontend parser. Strip COMPLETE blocks and an UNCLOSED tail
			#    (Phi may spend the whole token budget thinking → empty summary,
			#    which yields no <voice> rather than a broken one).
			#  - Any <voice> tags the model added; surrounding quotes.
			text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
			text = re.sub(r"<think>.*$", "", text, flags=re.S)
			text = re.sub(r"</?voice>", "", text).strip()
			text = text.strip("\"'")
			# Cap at 280 chars on a sentence boundary if possible.
			if len(text) > 280:
				cut = text[:280]
				period = cut.rfind(".")
				text = cut[: period + 1] if period > 50 else cut
			return text
		except Exception:
			return ""

	@staticmethod
	def _wrap_reasoning_chunk(text: str) -> Dict[str, Any]:
		"""A delta.reasoning_content chunk: the reasoning of a client that reads it from its own field."""
		return {
			"object": "chat.completion.chunk",
			"choices": [{"index": 0, "delta": {"reasoning_content": text}, "finish_reason": None}],
		}

	@staticmethod
	def _wrap_content_chunk(text: str) -> Dict[str, Any]:
		"""Synthesise a delta.content chunk for the splice's tail close-tag."""
		return {
			"object": "chat.completion.chunk",
			"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
		}


# ---------------------------------------------------------------------------
# Async engine — used by Socket.IO chat path via `engine.generate_stream(...)`
# ---------------------------------------------------------------------------
class LlamaServerEngine(LLMEngine):
	def __init__(
		self,
		*,
		base_url: str,
		system_prompt: str = "",
		params: Optional[Dict[str, Any]] = None,
		model_family: str = "gemma",
		llama_server_model: Optional[str] = None,
	) -> None:
		self.base_url = base_url.rstrip("/")
		self.default_system_prompt = system_prompt or ""
		self.params = params or {}
		# Active model family — gates model-specific response handling
		# (tool-call arg expansion, <eos> stop). Defaults to gemma so an
		# entry without the key keeps historical behaviour.
		self.model_family = (model_family or "gemma").strip().lower()
		# Model name used for forwarding when llama-server is in router mode
		# (multiple models hosted in one process; request must include `model`
		# field to select). Single-model llama-server ignores the field.
		# Prefer the explicit arg (agent_config's chat-model `model_id`, which
		# adapter/llama_cpp_preset.py also uses as the [section] header so the
		# two can't drift); else a params key. NO 'gemma-4' fallback — a
		# missing model_id is a bug that would silently forward 'gemma-4' and
		# load the wrong 5GB model. Fail loudly instead.
		_resolved = llama_server_model or self.params.get("llama_server_model")
		if not _resolved:
			raise ValueError(
				"LlamaServerEngine: active model_id not provided (llama_server_model / "
				"params['llama_server_model'] both empty); refusing silent gemma-4 fallback")
		self._llama_server_model = str(_resolved)

		# Generation defaults — same shape LlamaCppEngine produces so that
		# openai_compat.py's `_merge_request_params(engine.default_gen, ...)`
		# and the Socket.IO path's `_merge_sampling(...)` keep working.
		self.default_gen: Dict[str, Any] = {
			"max_tokens": int(self.params.get("max_tokens", 512)),
			"temperature": float(self.params.get("temperature", 0.7)),
			"top_k": int(self.params.get("top_k", 40)),
			"top_p": float(self.params.get("top_p", 0.95)),
			"min_p": float(self.params.get("min_p", 0.0)),
		}
		stops = self.params.get("stop") or []
		if isinstance(stops, (list, tuple)):
			self.default_gen["stop"] = list(stops)

		# Sync proxy used by the OpenAI REST path (called from a thread executor).
		self.llm = _LlamaServerProxy(
			base_url=self.base_url,
			default_model=self._llama_server_model,
			model_family=self.model_family,
		)

	# --- internal helpers (mirror LlamaCppEngine) -----------------------
	def _read_text_file(self, p: Optional[str]) -> str:
		if not p:
			return ""
		path = Path(p)
		return path.read_text(encoding="utf-8")

	def _merge_sampling(self, overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
		merged = dict(self.default_gen)
		if overrides:
			merged.update(overrides)
		return merged

	# --- async streaming path used by Socket.IO Chat events -------------
	async def generate_stream(
		self,
		prompt: str,
		*,
		cancel: threading.Event,
		system_prompt_path: Optional[str] = None,
		sampling_overrides: Optional[Dict[str, Any]] = None,
		preamble: Optional[str] = None,
	) -> AsyncGenerator[str, None]:
		# Build messages identically to LlamaCppEngine — this is what
		# agent_server has shipped to the model for the Socket.IO chat path
		# all along. No semantic change.
		system_text = (
			self._read_text_file(system_prompt_path) if system_prompt_path
			else (self.default_system_prompt or "")
		)
		messages: List[Dict[str, str]] = []
		if system_text.strip():
			messages.append({"role": "system", "content": system_text})
		if preamble:
			preamble_str = str(preamble).strip()
			if preamble_str:
				messages.append({"role": "system", "content": f"Conversation context:\n{preamble_str}"})
		messages.append({"role": "user", "content": prompt})

		gen = self._merge_sampling(sampling_overrides)
		payload: Dict[str, Any] = {"messages": messages, "stream": True, "model": self._llama_server_model, **gen}

		# Async http stream — never blocks the event loop. Connect fast,
		# read with generous timeout (long generations can take minutes).
		timeout = httpx.Timeout(connect=10.0, read=600.0, write=10.0, pool=10.0)
		url = f"{self.base_url}/v1/chat/completions"
		splice = _ThinkingSplice()
		async with httpx.AsyncClient(timeout=timeout) as client:
			async with client.stream("POST", url, json=payload) as resp:
				resp.raise_for_status()
				async for line in resp.aiter_lines():
					if cancel.is_set():
						return
					if not line.startswith("data: "):
						continue
					body = line[6:]
					if body.strip() == "[DONE]":
						tail = splice.finalise()
						if tail:
							yield tail
						return
					try:
						chunk = json.loads(body)
					except json.JSONDecodeError:
						continue
					if not chunk.get("choices"):
						continue
					delta = chunk["choices"][0].get("delta") or {}
					piece = splice.feed(delta)
					if piece:
						yield piece

	def __repr__(self) -> str:
		return f"<LlamaServerEngine base_url={self.base_url!r} max_tokens={self.default_gen.get('max_tokens', '?')}>"
