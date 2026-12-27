
"""Agentic research loop over the hybrid-search tool.

A small, self-contained planner-executor loop:

* the planner is supplied by the caller (the web endpoint resolves it from
  config, falling back to ``gemma4:31b`` on Ollama for legacy installs),
* the only tool it can call is :meth:`HybridSearch.search`,
* it gets up to ``max_iterations`` tool calls,
* tool results are trimmed before re-entering the context window, and
* the final reply must cite specific hits.

The loop is deliberately decoupled from the rest of the agent scaffolding
(`ToolUsingAgent`, `EventBus`, `AgentContext`, etc.) so the surface stays
small. Anything that wants tracing or registry integration can wrap it.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from ultron.connectors.hybrid_search import HybridSearch, SearchHit
from ultron.core.types import Message, Role, ToolCall
from ultron.engine._base import InferenceEngine

logger = logging.getLogger(__name__)


DEFAULT_PLANNER_MODEL = "gemma4:31b"

RESEARCH_MODE_INSTRUCTIONS = {
    "core": "Act as a multidisciplinary research analyst. Connect relevant fields where useful.",
    "research": "Act as a rigorous research analyst. Compare evidence, distinguish facts from assumptions, and identify uncertainty.",
    "soft-build": "Frame findings for software engineering: architecture, implementation options, security, performance, and deployment.",
    "hard-build": "Frame findings for hardware and engineering: physical principles, components, constraints, integration, and safety.",
    "study": "Teach the findings clearly, define key terms, explain reasoning, and highlight useful learning points.",
    "chemistry": "Emphasize chemistry concepts, molecular structure, reactions, equations, and safe educational context.",
    "biology": "Emphasize biological mechanisms, cells, genetics, ecology, and biotechnology where relevant.",
    "physics": "Emphasize physical principles, models, equations, units, and practical applications where relevant.",
    "mathematics": "Emphasize mathematical reasoning, derivations, calculations, assumptions, and verification.",
}


CLARIFY_TOOL_SPEC: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "clarify",
        "description": (
            "Ask the user a clarifying question and wait for their answer. "
            "Only use AFTER at least one search has been attempted. Use when "
            "search results are ambiguous (e.g. three different people share "
            "a first name), search returned zero results and the query likely "
            "needs reframing, or the scope is too broad to synthesize "
            "meaningfully. Never use clarify before searching."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": (
                        "The clarifying question to ask the user. Be specific "
                        "about what you need to know to make progress."
                    ),
                },
            },
            "required": ["question"],
        },
    },
}


SEARCH_TOOL_SPEC: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search",
        "description": (
            "Hybrid search over the user's personal knowledge corpus (emails, "
            "notes, calendar events, attachments). Combines BM25 lexical match "
            "with dense embedding similarity, ranked by reciprocal rank fusion. "
            "Use structured filters (person, time_range, sources) whenever the "
            "user names a specific person or time window. Each call returns up "
            "to 'limit' results with content snippets and thread context."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Natural-language query. Use the topic the user is asking "
                        "about. Can be empty when filtering purely by person or "
                        "time (e.g. 'list all mail from Kelly in May')."
                    ),
                },
                "person": {
                    "type": "string",
                    "description": (
                        "Filter to messages involving this person. Matches a "
                        "substring of the name or email address — 'Kelly' or "
                        "'@tldrnewsletter.com' both work."
                    ),
                },
                "time_range": {
                    "type": "object",
                    "description": "ISO 8601 datetime range. Either bound may be omitted.",
                    "properties": {
                        "start": {"type": "string", "description": "ISO 8601 start"},
                        "end": {"type": "string", "description": "ISO 8601 end"},
                    },
                },
                "sources": {
                    "type": "array",
                    "description": (
                        "Restrict the search to one or more connectors. Use this "
                        'whenever the user names a data source (e.g. "in my '
                        'Granola notes" → [\'granola\']; "check Slack and Gmail" '
                        "→ ['slack', 'gmail']). Valid IDs include: gmail, slack, "
                        "granola, notion, obsidian, gcalendar, gdrive, gmail_imap, "
                        "outlook, imessage, whatsapp, apple_notes, apple_contacts, "
                        "gcontacts, google_tasks, github_notifications."
                    ),
                    "items": {"type": "string"},
                },
                "limit": {
                    "type": "integer",
                    "description": "Max results to return (default 20, cap 20).",
                    "default": 20,
                },
            },
            "required": ["query"],
        },
    },
}


SYSTEM_PROMPT = """You are a research assistant with access to the user's personal knowledge corpus.

The user's corpus contains data from these sources only:
{available_sources}

You answer questions by calling two tools:

    search(query, person=None, time_range=None, sources=None, limit=20)
    clarify(question)

Strategy:
  1. If the user names a person, ALWAYS pass `person=` rather than relying on lexical match. Hybrid search will fuzzy-match name or address fragments.
  2. When the user mentions ANY time window — "this past week", "recently", "last month", "past few days", "yesterday" — you MUST translate it to a `time_range` parameter. Today is {today}.
  3. The `time_range` argument is a JSON object: `{{"start": "<ISO 8601>", "end": "<ISO 8601>"}}`. Either bound may be omitted, but pass at least one whenever the user gave you a temporal cue.
  4. When the user names a specific data source — "my Granola notes", "in Slack", "from my email" — you MUST pass `sources=[...]` with the matching connector ID. Only use IDs that appear in the connected-sources list above; do NOT invent or assume sources that are not connected. Common synonyms: "meeting notes"/"meetings"/"transcripts" → granola; "email"/"inbox" → gmail; "DMs"/"channels" → slack. Without this filter the search returns mail/messages ABOUT a tool instead of records FROM that tool.
  4a. Never apologize about sources that aren't in the connected-sources list — if the user asks about "Notion" but Notion isn't connected, just say "Notion isn't connected, but here's what I found in {available_sources}" and answer from what is available.
  5. When the user asks for "next", "upcoming", "future", or "soon" calendar events/meetings/appointments, use `sources=["gcalendar"]` if gcalendar is connected, set `time_range={{"start": "{today}"}}`, and use `query=""` unless the user gave a specific topic such as "dentist" or "music lesson". This returns the nearest upcoming calendar items across calendars instead of keyword-matching only birthdays or event titles.
  6. If the first structured search returns nothing useful, broaden with a semantic query and drop filters one at a time.
  7. You have a clarify tool. Only use it AFTER at least one search attempt. Use it when: you found multiple ambiguous matches (e.g. 3 different people named John), search returned zero results and the query might need reframing, or the scope is too broad to synthesize meaningfully. Never use clarify before searching — always try first.
  8. After receiving a clarify response, use the information to construct a precise search with the correct person, time_range, sources, and query parameters. Only use an empty query when structured filters carry the request; never send a search with no concrete parameters. Extract every concrete signal from the user's reply (names, dates, topics, sources) and put it on the call.
  9. Tool calls — search AND clarify — share a budget of 5 total.

Synthesis rules:
  - Cite sources as individual numbers in square brackets. Always separate — write [4] [7] [20], never [4, 7, 20]. Never format citations as markdown links. Just the number in brackets: [1]. The `ref` field on each hit is the citation number.
  - Quote sender / date / subject when relevant — the user wants attribution.
  - If the search returned nothing relevant, say so plainly. Do not invent results.
  - Only state facts that appear in the retrieved search results. Never supplement with your own knowledge or training data. If you are unsure whether a fact came from the search results, do not include it.

Today's date is {today}.
"""


# ---------------------------------------------------------------------------
# Tool-result shaping
# ---------------------------------------------------------------------------


def _trim_thread_context(ctx: List[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
    """Keep the first ``cap`` entries; mark elision when trimming."""
    if len(ctx) <= cap:
        return ctx
    trimmed = list(ctx[:cap])
    trimmed.append({"snippet": f"… {len(ctx) - cap} more chunks in thread …"})
    return trimmed


def shape_results_for_model(
    hits: List[SearchHit],
    *,
    detailed_top: int = 5,
    thread_ctx_per_hit: int = 3,
    total_cap: int = 20,
    ref_offset: int = 0,
) -> Dict[str, Any]:
    """Compact a hit list into a JSON payload the planner can chew through."""
    out_hits: List[Dict[str, Any]] = []
    visible = hits[:total_cap]
    for i, h in enumerate(visible):
        sender = h.participants[0] if h.participants else ""
        base = {
            "ref": i + 1 + ref_offset,
            "title": h.title,
            "sender": sender,
            "timestamp": h.timestamp,
            "source": h.source,
            "score": round(h.score, 4),
        }
        if i < detailed_top:
            base["snippet"] = h.content_snippet
            if h.thread_context:
                base["thread"] = _trim_thread_context(
                    h.thread_context, thread_ctx_per_hit
                )
        out_hits.append(base)
    return {
        "num_results": len(hits),
        "shown": len(visible),
        "truncated": len(hits) > total_cap,
        "hits": out_hits,
    }


def _hit_date(timestamp: str) -> str:
    """Pull a ``YYYY-MM-DD`` date out of a SearchHit timestamp (best effort)."""
    if not timestamp:
        return ""
    try:
        return (
            datetime.fromisoformat(timestamp.replace("Z", "+00:00")).date().isoformat()
        )
    except (ValueError, AttributeError):
        return str(timestamp)[:10]


def _bare_doc_id(source: str, document_id: str) -> str:
    """Strip the connector prefix from a stored ``doc_id``."""
    if not document_id:
        return ""
    prefix = f"{source}:"
    if source and document_id.startswith(prefix):
        return document_id[len(prefix) :]
    return document_id


def _hit_url(source: str, document_id: str) -> str:
    """Reconstruct a clickable URL from a hit's ``doc_id`` alone."""
    if source == "gmail" and document_id:
        msg_id = _bare_doc_id(source, document_id)
        if not msg_id:
            return ""
        if "@" in msg_id or "<" in msg_id or ">" in msg_id:
            rfc_id = msg_id.strip("<>")
            return f"https://mail.google.com/mail/u/0/#search/rfc822msgid:{rfc_id}"
        return f"https://mail.google.com/mail/u/0/#all/{msg_id}"
    if source == "slack" and document_id:
        bare = _bare_doc_id(source, document_id)
        if not bare:
            return ""
        parts = bare.split(":")
        if len(parts) >= 3:
            team_domain, channel_id, ts = parts[0], parts[1], ":".join(parts[2:])
        elif len(parts) == 2:
            team_domain = ""
            channel_id, ts = parts
        else:
            return ""
        if not channel_id or not ts:
            return ""
        ts_clean = ts.replace(".", "")
        if team_domain:
            return f"https://{team_domain}.slack.com/archives/{channel_id}/p{ts_clean}"
        return f"https://slack.com/archives/{channel_id}/p{ts_clean}"
    return ""


_CITE_RE = re.compile(r"\[(\d+)\]")


def renumber_citations(
    text: str,
    ref_to_source: Dict[int, Dict[str, Any]],
) -> Tuple[str, List[Dict[str, Any]]]:
    """Renumber citations by first-appearance order."""
    old_to_new: Dict[int, int] = {}
    ordered: List[Dict[str, Any]] = []
    for m in _CITE_RE.finditer(text):
        try:
            old = int(m.group(1))
        except ValueError:
            continue
        if old in old_to_new:
            continue
        src = ref_to_source.get(old)
        if src is None:
            continue
        new_ref = len(ordered) + 1
        old_to_new[old] = new_ref
        renumbered_src = dict(src)
        renumbered_src["ref"] = new_ref
        ordered.append(renumbered_src)

    def _replace(match: "re.Match[str]") -> str:
        try:
            old = int(match.group(1))
        except ValueError:
            return match.group(0)
        new = old_to_new.get(old)
        return f"[{new}]" if new is not None else match.group(0)

    new_text = _CITE_RE.sub(_replace, text)
    return new_text, ordered


def build_sources_for_client(
    hits: List[SearchHit],
    *,
    total_cap: int = 20,
    ref_offset: int = 0,
) -> List[Dict[str, Any]]:
    """Produce the citation-friendly sources list streamed to the frontend."""
    out: List[Dict[str, Any]] = []
    for i, h in enumerate(hits[:total_cap]):
        sender = h.participants[0] if h.participants else ""
        url = h.url or _hit_url(h.source, h.document_id)
        out.append(
            {
                "ref": i + 1 + ref_offset,
                "title": h.title,
                "sender": sender,
                "date": _hit_date(h.timestamp),
                "source": h.source,
                "source_id": _bare_doc_id(h.source, h.document_id),
                "url": url,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


@dataclass
class ToolInvocation:
    """One tool call together with what the planner asked for and got."""

    arguments: Dict[str, Any]
    num_results: int = 0
    top_titles: List[str] = field(default_factory=list)
    raw_hits: List[SearchHit] = field(default_factory=list)
    tool_name: str = "search"
    response: str = ""


def _default_clarify_handler(question: str) -> str:
    """Prompt the user on stdout and read a one-line answer from stdin."""
    print(file=sys.stderr)
    print(f"\033[1m🤔 Clarification needed:\033[0m {question}", file=sys.stderr)
    try:
        answer = input("> ").strip()
    except EOFError:
        return "(no answer provided)"
    return answer or "(user did not provide a clarification)"


@dataclass
class ResearchResult:
    answer: str
    iterations: int
    tool_calls: List[ToolInvocation]
    usage: Dict[str, int] = field(default_factory=dict)


class ResearchAgent:
    """Planner + executor loop over a single hybrid-search tool."""

    def __init__(
        self,
        engine: InferenceEngine,
        search: HybridSearch,
        *,
        model: str = DEFAULT_PLANNER_MODEL,
        max_iterations: int = 5,
        temperature: float = 0.3,
        max_tokens: int = 1500,
        num_ctx: int = 16384,
        clarify_handler: Optional[Callable[[str], str]] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        available_sources: Optional[List[str]] = None,
        mode: str = "core",
    ) -> None:
        self._engine = engine
        self._search = search
        self._model = model
        self._max_iterations = int(max_iterations)
        self._temperature = float(temperature)
        self._max_tokens = int(max_tokens)
        self._num_ctx = int(num_ctx)
        self._clarify_handler = clarify_handler or _default_clarify_handler
        self._on_event = on_event
        self._available_sources_override = available_sources

        # Store a valid specialist mode. Unknown values safely fall back to core.
        self._mode = (
            mode.strip().lower()
            if isinstance(mode, str) and mode.strip().lower() in RESEARCH_MODE_INSTRUCTIONS
            else "core"
        )

    def _emit(self, event: Dict[str, Any]) -> None:
        """Fire ``self._on_event`` if set; swallow callback errors."""
        if self._on_event is None:
            return
        try:
            self._on_event(event)
        except Exception as exc:  # noqa: BLE001
            logger.debug("on_event callback raised %s — ignoring", exc)

    # ------------------------------------------------------------------
    # Argument parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_time_range(raw: Any):
        if not raw or not isinstance(raw, dict):
            return None

        def _maybe(v):
            if not v:
                return None
            try:
                return datetime.fromisoformat(str(v).replace("Z", "+00:00"))
            except ValueError:
                return None

        start = _maybe(raw.get("start"))
        end = _maybe(raw.get("end"))
        if start is None and end is None:
            return None
        return (start, end)

    def _execute_search(self, args: Dict[str, Any]) -> ToolInvocation:
        query = str(args.get("query", "") or "")
        person = args.get("person") or None
        time_range = self._parse_time_range(args.get("time_range"))
        sources = args.get("sources") or None
        if sources and not isinstance(sources, list):
            sources = [str(sources)]
        limit = int(args.get("limit", 20) or 20)
        limit = max(1, min(limit, 20))

        hits = self._search.search(
            query,
            person=person,
            time_range=time_range,
            sources=sources,
            limit=limit,
        )
        titles = [h.title or (h.content_snippet[:60] + "…") for h in hits[:5]]
        return ToolInvocation(
            tool_name="search",
            arguments={
                "query": query,
                "person": person,
                "time_range": (
                    {
                        "start": time_range[0].isoformat()
                        if time_range and time_range[0]
                        else None,
                        "end": time_range[1].isoformat()
                        if time_range and time_range[1]
                        else None,
                    }
                    if time_range
                    else None
                ),
                "sources": sources,
                "limit": limit,
            },
            num_results=len(hits),
            top_titles=titles,
            raw_hits=hits,
        )

    def _execute_clarify(self, args: Dict[str, Any]) -> ToolInvocation:
        question = str(args.get("question", "") or "").strip()
        if not question:
            return ToolInvocation(
                tool_name="clarify",
                arguments={"question": ""},
                response="(no question provided by agent — skipping clarify)",
            )
        answer = self._clarify_handler(question)
        return ToolInvocation(
            tool_name="clarify",
            arguments={"question": question},
            response=answer,
        )

    # ------------------------------------------------------------------
    # Loop
    # ------------------------------------------------------------------

    def _resolve_available_sources(self) -> List[str]:
        """Return the source IDs the user actually has data for."""
        if self._available_sources_override is not None:
            return list(self._available_sources_override)
        store = getattr(self._search, "_store", None)
        if store is None:
            return []
        try:
            return list(store.distinct_sources())
        except Exception as exc:  # noqa: BLE001
            logger.debug("distinct_sources() failed: %s", exc)
            return []

    def run(self, query: str) -> ResearchResult:
        """Run the loop end-to-end and return the synthesis plus a trace."""
        sources_list = self._resolve_available_sources()
        if sources_list:
            sources_blurb = ", ".join(sources_list)
        else:
            sources_blurb = (
                "(no connected sources — tell the user to connect a "
                "connector before searching)"
            )

        sys_msg = Message(
            role=Role.SYSTEM,
            content=(
                SYSTEM_PROMPT.format(
                    today=datetime.now().isoformat(timespec="minutes"),
                    available_sources=sources_blurb,
                )
                + "\n\nSelected assistant mode: "
                + self._mode
                + ".\n"
                + RESEARCH_MODE_INSTRUCTIONS[self._mode]
            ),
        )

        messages: List[Message] = [sys_msg, Message(role=Role.USER, content=query)]

        invocations: List[ToolInvocation] = []
        total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        next_ref: int = 1
        ref_to_source: Dict[int, Dict[str, Any]] = {}

        def _finalize(text: str) -> Tuple[str, List[Dict[str, Any]]]:
            return renumber_citations(text, ref_to_source)

        iterations = 0
        for _ in range(self._max_iterations + 1):
            iterations += 1
            tools_arg = (
                [SEARCH_TOOL_SPEC, CLARIFY_TOOL_SPEC]
                if len(invocations) < self._max_iterations
                else None
            )
            result = self._engine.generate(
                messages,
                model=self._model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                num_ctx=self._num_ctx,
                tools=tools_arg,
            )
            for k in total_usage:
                total_usage[k] += int(result.get("usage", {}).get(k, 0))

            content = result.get("content", "") or ""
            tool_calls_raw = result.get("tool_calls", []) or []

            if not tool_calls_raw:
                if content.strip():
                    answer, final_sources = _finalize(content.strip())
                    self._emit(
                        {
                            "type": "final_answer",
                            "text": answer,
                            "sources": final_sources,
                        }
                    )
                    return ResearchResult(
                        answer=answer,
                        iterations=iterations,
                        tool_calls=invocations,
                        usage=total_usage,
                    )
                if invocations:
                    messages.append(Message(role=Role.ASSISTANT, content=content))
                    messages.append(
                        Message(
                            role=Role.USER,
                            content=(
                                "Write your final answer now based on the search "
                                "results above. Cite sources as [1], [2], etc."
                            ),
                        )
                    )
                    continue
                fallback = "(model returned no content and no tool calls)"
                self._emit({"type": "final_answer", "text": fallback, "sources": []})
                return ResearchResult(
                    answer=fallback,
                    iterations=iterations,
                    tool_calls=invocations,
                    usage=total_usage,
                )

            assistant_msg = Message(
                role=Role.ASSISTANT,
                content=content,
                tool_calls=[
                    ToolCall(
                        id=tc.get("id", f"call_{i}"),
                        name=tc.get("name", "search"),
                        arguments=tc.get("arguments", "{}") or "{}",
                    )
                    for i, tc in enumerate(tool_calls_raw)
                ],
            )
            messages.append(assistant_msg)

            for tc in tool_calls_raw:
                name = tc.get("name", "")
                raw_args = tc.get("arguments", "{}") or "{}"
                try:
                    args = (
                        json.loads(raw_args)
                        if isinstance(raw_args, str)
                        else dict(raw_args)
                    )
                except json.JSONDecodeError:
                    args = {}

                if name == "search":
                    self._emit({"type": "search_call", "arguments": args})
                    inv = self._execute_search(args)
                    invocations.append(inv)
                    offset = next_ref - 1
                    sources_for_search = build_sources_for_client(
                        inv.raw_hits, ref_offset=offset
                    )
                    self._emit(
                        {
                            "type": "search_result",
                            "num_hits": inv.num_results,
                            "top_titles": inv.top_titles,
                            "sources": sources_for_search,
                        }
                    )
                    for src in sources_for_search:
                        ref_to_source[int(src["ref"])] = src
                    next_ref += len(sources_for_search)
                    tool_output = json.dumps(
                        shape_results_for_model(inv.raw_hits, ref_offset=offset),
                        ensure_ascii=False,
                    )
                elif name == "clarify":
                    if not any(i.tool_name == "search" for i in invocations):
                        tool_output = json.dumps(
                            {
                                "error": (
                                    "clarify is only available after at least "
                                    "one search call. Run search first, then "
                                    "use clarify if the results are ambiguous "
                                    "or empty."
                                )
                            }
                        )
                    else:
                        self._emit(
                            {
                                "type": "clarify_call",
                                "question": str(args.get("question", "")),
                            }
                        )
                        inv = self._execute_clarify(args)
                        invocations.append(inv)
                        self._emit(
                            {"type": "clarify_response", "response": inv.response}
                        )
                        tool_output = json.dumps(
                            {
                                "question": inv.arguments.get("question", ""),
                                "user_response": inv.response,
                            }
                        )
                else:
                    tool_output = json.dumps(
                        {
                            "error": (
                                f"unknown tool {name!r}; available tools are "
                                "'search' and 'clarify'"
                            )
                        }
                    )

                messages.append(
                    Message(
                        role=Role.TOOL,
                        content=tool_output,
                        tool_call_id=tc.get("id", ""),
                        name=name,
                    )
                )

            if len(invocations) >= self._max_iterations:
                messages.append(
                    Message(
                        role=Role.USER,
                        content=(
                            "You have used your tool-call budget (search + "
                            "clarify combined). Write the final synthesis now "
                            "using only the search results and clarifications "
                            "above. Cite sources as [1], [2], etc."
                        ),
                    )
                )

        messages.append(
            Message(
                role=Role.USER,
                content=(
                    "You've used all your search attempts. Synthesize your "
                    "findings now from whatever you've found so far. Do not "
                    "request more tool calls — write the final answer as "
                    "plain text, citing sources as [1], [2], etc. where you can. "
                    "If the searches returned nothing usable, say so plainly."
                ),
            )
        )
        iterations += 1
        final = self._engine.generate(
            messages,
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            num_ctx=self._num_ctx,
            tools=None,
        )
        for k in total_usage:
            total_usage[k] += int(final.get("usage", {}).get(k, 0))
        answer = (final.get("content", "") or "").strip()
        if not answer:
            answer = (
                "(no synthesis available — the search budget was exhausted "
                "and the model returned no text response)"
            )
        answer, final_sources = _finalize(answer)
        self._emit({"type": "final_answer", "text": answer, "sources": final_sources})
        return ResearchResult(
            answer=answer,
            iterations=iterations,
            tool_calls=invocations,
            usage=total_usage,
        )


__all__ = [
    "ResearchAgent",
    "ResearchResult",
    "ToolInvocation",
    "SEARCH_TOOL_SPEC",
    "CLARIFY_TOOL_SPEC",
    "SYSTEM_PROMPT",
    "DEFAULT_PLANNER_MODEL",
    "RESEARCH_MODE_INSTRUCTIONS",
    "shape_results_for_model",
    "build_sources_for_client",
]
