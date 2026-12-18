"""Convert external datasets to the common chat/envelope training format.

Common format (same envelope shape as the private API, different tools):
  messages = [system(tool names + envelope), user(JSON: tools+instruction),
              assistant({"calls":[...]} or {"ask":{...}})]
  meta     = {source, kind: act|ask|decline, license}

Important format difference vs private data: external examples carry their
tool schema in the user prompt (the APIs are unseen and numerous), while
private training uses the arm-A prompt with no schema. External data
therefore teaches schema-reading and ask/act policy, not private-schema
memorization. See docs/TRAINING.md.

Per-source notes (validated against real rows 2026-12-17, public
unauthenticated access only, no HF token):
- SGD (Deliangus/schema_guided_dstc8 clone of google-research-datasets/
  schema_guided_dstc8): CC BY-SA 4.0, English. Real rows: speaker is int
  (0=user, 1=system), frames carry `service`, service_call parameters are
  parallel lists {parameter_slot_name, parameter_canonical_value}, dialogue
  act REQUEST is int 13. The datasets-server viewer is broken for this repo
  (501: card config points at a misspelled validation path), so --fetch
  range-samples seeded byte offsets of data/train.jsonl at a pinned
  revision instead of downloading the 264MB file. Filter
  Calendar/Messaging/Alarm/Events; in the sampled train dialogues only
  Calendar/Events actually occur. Conversion takes the first service_call
  belonging to a kept service, with the user utterances since the previous
  service call as the instruction (so slot values the call uses are visible
  in the prompt); a kept-service REQUEST with no later call becomes an ask.
  No tool schema ships in this repo, so `tools` is the service-name list.
  Share-alike: do not publish converted rows without checking obligations.
- Salesforce/APIGen-MT-5k: CC BY-NC 4.0 (non-commercial; resume/research
  use only). Real rows: {conversations, tools (JSON string, 14-16 tools,
  ~9-11k chars), system (policy, ~6k chars)}. Full schema+policy cannot fit
  the 1,024-token training length, so tools are compacted to
  {name, params:{param:type}, required} signatures (descriptions and the
  policy text dropped; tool selection among all tools is preserved).
  One example per trajectory: first non-`think` tool call, with all user
  turns before that call as the instruction. (Literal first-user-turn-only
  pairing leaks: the first call is usually find_user_id_*/get_*_details
  whose arguments are only supplied in a later user turn after the agent
  asks; pairing it with the first turn alone would teach inventing IDs.)
- twinkle-ai/tw-function-call-reasoning-10k: CC BY 4.0, Traditional
  Chinese. Real rows carry query_zhtw / tools (JSON string) / answer (JSON
  list of calls) / think / messages; conversion uses query_zhtw + answer,
  so the <think> CoT never enters the example. No-call rows are dropped.
- nvidia/When2Call: CC BY 4.0, gated=false and publicly downloadable
  unauthenticated (re-verified 2026-12-17; README states CC BY 4.0 and
  "ready for commercial use"). Train configs only, test split untouched:
  train_sft is ~all ask/decline (plain-text assistant replies), train_pref
  chosen_response is ~1/3 <TOOLCALL> act examples, so act rows come from
  train_pref chosen and ask/decline rows from train_sft, balanced
  100 act / 50 ask / 50 decline. Ask/decline kind is classified from the
  reply text (unable/cannot/... -> decline; question -> ask; anything else,
  e.g. a direct answer that cannot fit the envelope, is dropped). The ask
  `q` is the dataset's own reply text; need=["more_info"] (extension of the
  private need-vocabulary; the private evaluator does not score these rows).

--check only reads public HF API metadata (no credentials, no downloads).
--fetch builds data/external_mix2000.jsonl + data/external_mix_stats.json:
seeded page sampling via the datasets-server rows API (APIGen-MT / tw /
When2Call) and seeded HTTP Range chunks (SGD), length-filtered to
<=950 estimated tokens (see estimate_tokens; the real Gemma-tokenizer
filter still runs on-pod), exact quotas 800/600/400/200 = 2,000. If a
quota is genuinely unfillable, the shortfall is filled from SGD/tw surplus
and flagged as a deviation in the stats file (never silently).
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import statistics
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATASETS = {
    "sgd": {"id": "Deliangus/schema_guided_dstc8",
            "license": "cc-by-sa-4.0", "quota": 800},
    "apigen_mt": {"id": "Salesforce/APIGen-MT-5k",
                  "license": "cc-by-nc-4.0", "quota": 600},
    "tw_function_call": {"id": "twinkle-ai/tw-function-call-reasoning-10k",
                         "license": "cc-by-4.0", "quota": 400},
    "when2call": {"id": "nvidia/When2Call",
                  "license": "cc-by-4.0", "quota": 200},
}

_ENVELOPE = ('只輸出一個 JSON 物件，不要其他文字。格式二選一：\n'
             '{"calls":[{"tool":"<tool>","args":{...}}]}\n'
             '{"ask":{"need":[...],"q":"<問題>"}}')

MAX_EST_TOKENS = 950  # conservative vs the 1,024 training length


def _row(source, kind, tool_names, user_payload, output):
    system = "你是助理。可用工具：" + ", ".join(tool_names or ["(見使用者訊息)"]) \
        + "。\n" + _ENVELOPE
    return {"messages": [
                {"role": "system", "content": system},
                {"role": "user",
                 "content": json.dumps(user_payload, ensure_ascii=False,
                                       separators=(",", ":"))},
                {"role": "assistant",
                 "content": json.dumps(output, ensure_ascii=False,
                                       separators=(",", ":"))}],
            "meta": {"source": source, "kind": kind,
                     "license": DATASETS[source]["license"]}}


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text or "",
                  flags=re.DOTALL).strip()


def _as_args_dict(args):
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except Exception:
            return {"raw": args}
    return {"value": args}


def parse_tool_calls(text):
    """Extract [{tool,args}] from <tool_call>/<TOOLCALL> blocks or bare JSON."""
    text = strip_think(text if isinstance(text, str) else "")
    calls = []
    for block in re.findall(r"<tool_call>(.*?)</tool_call>|"
                            r"<TOOLCALL>(.*?)</TOOLCALL>", text, re.DOTALL):
        block = (block[0] or block[1]).strip()
        try:
            obj = json.loads(block)
        except Exception:
            continue
        for o in obj if isinstance(obj, list) else [obj]:
            if isinstance(o, dict) and (o.get("name") or o.get("tool")):
                calls.append({"tool": o.get("name") or o.get("tool"),
                              "args": _as_args_dict(
                                  o.get("arguments", o.get("args", {})))})
    if calls:
        return calls
    try:
        obj = json.loads(text)
    except Exception:
        return []
    if isinstance(obj, dict) and "calls" in obj:
        return [{"tool": c.get("tool") or c.get("name"),
                 "args": _as_args_dict(c.get("args", c.get("arguments", {})))}
                for c in obj["calls"] if isinstance(c, dict)
                and (c.get("tool") or c.get("name"))]
    if isinstance(obj, dict) and (obj.get("name") or obj.get("tool")):
        return [{"tool": obj.get("name") or obj.get("tool"),
                 "args": _as_args_dict(
                     obj.get("arguments", obj.get("args", {})))}]
    if isinstance(obj, list):
        return [{"tool": o.get("name") or o.get("tool"),
                 "args": _as_args_dict(o.get("arguments", o.get("args", {})))}
                for o in obj if isinstance(o, dict)
                and (o.get("name") or o.get("tool"))]
    return []


def _parse_tools(tools):
    """Tools field -> list of tool dicts (accepts JSON string / list of
    JSON strings / list of dicts). Unparseable entries are kept as strings."""
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except Exception:
            return [tools]
    if not isinstance(tools, list):
        return [tools] if tools else []
    out = []
    for t in tools:
        if isinstance(t, str):
            try:
                out.append(json.loads(t))
                continue
            except Exception:
                pass
        out.append(t)
    return out


def _tool_names(tools):
    names = []
    for t in tools:
        if isinstance(t, dict):
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            names.append(fn.get("name") or str(t)[:40])
        else:
            names.append(str(t)[:40])
    return names


def compact_tool_schema(tools):
    """Full tool schemas -> {name, params:{param:type}, required[, enum]}.

    Needed for APIGen-MT, whose 14-16 full schemas (~9-11k chars) plus
    policy text cannot fit the 1,024-token training length at all."""
    out = []
    for t in _parse_tools(tools):
        if not isinstance(t, dict):
            out.append({"name": str(t), "params": {}, "required": []})
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        params = fn.get("parameters") or {}
        props = params.get("properties") if isinstance(params, dict) else None
        sig, enums = {}, {}
        for k, v in (props or params or {}).items():
            if k in ("type", "required", "properties"):
                continue
            if isinstance(v, dict):
                sig[k] = v.get("type", "")
                if isinstance(v.get("enum"), list) and len(v["enum"]) <= 8:
                    enums[k] = v["enum"]
            else:
                sig[k] = str(v)
        entry = {"name": fn.get("name"), "params": sig,
                 "required": params.get("required", [])
                 if isinstance(params, dict) else []}
        if enums:
            entry["enum"] = enums
        out.append(entry)
    return out


_CJK = re.compile(r"[㐀-鿿豈-﫿぀-ヿ가-힯]")


def estimate_tokens(row):
    """Rough local token estimate over all message contents.

    chars/3 when the text is CJK-heavy (>10% CJK chars), else chars/4.
    Deliberately crude; rows are dropped above MAX_EST_TOKENS=950 and the
    real Gemma-tokenizer <=1,024 filter still runs on-pod before training."""
    text = "".join(m["content"] for m in row["messages"])
    if not text:
        return 0
    divisor = 3 if len(_CJK.findall(text)) / len(text) > 0.10 else 4
    return len(text) / divisor


def validate_row(row):
    """Envelope contract: [system,user,assistant], assistant is valid JSON
    with exactly one of calls/ask, well-typed. Returns (ok, reason)."""
    msgs = row.get("messages") or []
    if [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
        return False, "bad_roles"
    try:
        out = json.loads(msgs[2]["content"])
    except Exception:
        return False, "assistant_not_json"
    if not isinstance(out, dict) or ("calls" in out) == ("ask" in out):
        return False, "envelope_not_exactly_one_of_calls_ask"
    if "calls" in out:
        if not isinstance(out["calls"], list) or not out["calls"]:
            return False, "empty_calls"
        for c in out["calls"]:
            if not isinstance(c.get("tool"), str) or not c["tool"] \
                    or not isinstance(c.get("args"), dict):
                return False, "bad_call_item"
    else:
        ask = out["ask"]
        if not isinstance(ask.get("need"), list) or not ask["need"] \
                or not isinstance(ask.get("q"), str) or not ask["q"]:
            return False, "bad_ask"
    return True, ""


# ---------------------------------------------------------------- SGD
_SGD_REQUEST_ACT = 13  # dialogue-act enum in the real rows (13 == REQUEST)


def _coerce_scalar(v):
    if isinstance(v, str):
        if v in ("True", "False"):
            return v == "True"
        if re.fullmatch(r"-?(0|[1-9]\d*)", v):
            return int(v)
        if re.fullmatch(r"-?\d+\.\d+", v):
            return float(v)
    return v


def _sgd_args(parameters):
    if isinstance(parameters, dict) and "parameter_slot_name" in parameters:
        names = parameters.get("parameter_slot_name") or []
        values = parameters.get("parameter_canonical_value") or []
        return {k: _coerce_scalar(v) for k, v in zip(names, values)}
    if isinstance(parameters, dict):
        return {k: _coerce_scalar(v) for k, v in parameters.items()}
    return {}


def convert_sgd_row(row, keep_domains=("Calendar", "Messaging", "Alarm", "Events")):
    """SGD dialogue -> one envelope example (validated on real rows).

    Takes the first service_call from a kept service; the instruction is the
    user utterances since the previous service call, so the slot values the
    call uses are visible. If no kept-service call exists but the system
    issued a REQUEST for a kept service, that becomes an ask example.
    Returns None when the domain is filtered out or neither exists."""
    domains = row.get("domains") or row.get("services") or []
    domain_names = [d if isinstance(d, str) else d.get("service_name", "")
                    for d in domains]

    def is_kept(service):
        if service is None:  # fixture rows carry no per-frame service
            return True
        return any(k.lower() in service.lower() for k in keep_domains)

    if domain_names and keep_domains and not any(
            is_kept(d) for d in domain_names):
        return None
    segment, ask_candidate = [], None
    for turn in row.get("turns", []):
        speaker = turn.get("speaker", turn.get("role"))
        is_user = speaker in (0, "USER", "user")
        utterance = turn.get("utterance") or turn.get("content") or ""
        if is_user:
            if utterance:
                segment.append(utterance)
            continue
        frames = turn.get("frames") or (
            [{"service_call": turn["service_call"]}]
            if turn.get("service_call") else [])
        turn_has_call = False
        for frame in frames:
            service = frame.get("service")
            sc = frame.get("service_call") or {}
            method = sc.get("method") or sc.get("name")
            if method:
                turn_has_call = True
                if is_kept(service) and segment:
                    payload = {"tools": domain_names,
                               "instruction": " ".join(segment)}
                    return _row("sgd", "act", [method], payload,
                                {"calls": [{"tool": method,
                                            "args": _sgd_args(
                                                sc.get("parameters"))}]})
            if ask_candidate is None and is_kept(service) and segment:
                slots = [a.get("slot") for a in frame.get("actions", [])
                         if a.get("act") in (_SGD_REQUEST_ACT, "REQUEST")
                         and not a.get("canonical_values")]
                if slots and utterance:
                    ask_candidate = (list(segment), utterance,
                                     [s for s in slots if s])
        if turn_has_call:
            segment = []
    if ask_candidate:
        seg, question, slots = ask_candidate
        payload = {"tools": domain_names, "instruction": " ".join(seg)}
        return _row("sgd", "ask", domain_names, payload,
                    {"ask": {"need": slots or ["more_info"], "q": question}})
    return None


# ---------------------------------------------------------------- APIGen-MT
def convert_apigen_mt_row(row):
    """APIGen-MT trajectory -> first non-think tool call as one example.

    Instruction = all user turns before that call (see module docstring for
    why first-turn-only would leak argument values). Tools are compacted to
    signatures so the row can fit the training length."""
    conv = row.get("conversations") or row.get("messages") or []
    user_turns, calls = [], []
    for turn in conv:
        role = turn.get("from") or turn.get("role")
        value = turn.get("value") or turn.get("content") or ""
        if role in ("human", "user"):
            user_turns.append(value)
        elif role in ("function_call", "tool", "gpt", "assistant"):
            parsed = [c for c in parse_tool_calls(value)
                      if c["tool"] != "think"]
            if parsed:
                calls = parsed
                break
    if not user_turns or not calls:
        return None
    tools = compact_tool_schema(row.get("tools") or
                                [c["tool"] for c in calls])
    return _row("apigen_mt", "act", _tool_names(tools),
                {"tools": tools, "instruction": "\n".join(user_turns)},
                {"calls": calls})


# ---------------------------------------------------------------- tw
def convert_tw_row(row):
    """tw-function-call row -> envelope, CoT stripped, no-call rows dropped.

    Prefers the structured fields (query_zhtw / tools / answer) so the
    <think> reasoning in messages/think never enters the example."""
    if row.get("answer") is not None and \
            (row.get("query_zhtw") or row.get("query")):
        calls = parse_tool_calls(row["answer"])
        if not calls:
            return None
        tools = _parse_tools(row.get("tools") or [c["tool"] for c in calls])
        instruction = strip_think(row.get("query_zhtw") or row["query"])
        return _row("tw_function_call", "act", _tool_names(tools),
                    {"tools": tools, "instruction": instruction},
                    {"calls": calls})
    messages = row.get("messages") or row.get("conversations") or []
    user_text, assistant_text = None, None
    for msg in messages:
        role = msg.get("role") or msg.get("from")
        content = msg.get("content") or msg.get("value") or ""
        if role in ("user", "human") and user_text is None:
            user_text = content
        if role in ("assistant", "gpt"):
            assistant_text = content
    if not user_text or not assistant_text:
        return None
    calls = parse_tool_calls(assistant_text)
    if not calls:
        return None
    tools = _parse_tools(row.get("tools") or [c["tool"] for c in calls])
    return _row("tw_function_call", "act", _tool_names(tools),
                {"tools": tools, "instruction": strip_think(user_text)},
                {"calls": calls})


# ---------------------------------------------------------------- When2Call
_DECLINE_RE = re.compile(
    r"\b(unable|cannot|can't|can not|not able|don't have the capability|"
    r"do not have the capability|no access to|not capable)\b", re.I)


def _classify_when2call_text(text):
    if _DECLINE_RE.search(text or ""):
        return "decline"
    if "?" in (text or "") or re.search(
            r"please (provide|specify|clarify|share)", text or "", re.I):
        return "ask"
    return None  # direct answer / unclassifiable: cannot fit the envelope


def convert_when2call_row(row):
    """When2Call row -> act/ask/decline envelope (need=more_info extension).

    Real rows: {tools: [JSON strings], messages: [user, assistant]} (SFT)
    or {tools, messages: [user], chosen_response} (pref). Legacy fixture
    shape {question, tools, behavior[, expected_response]} also accepted."""
    tools = _parse_tools(row.get("tools") or row.get("tool_spec") or [])
    tool_names = _tool_names(tools)
    question = row.get("question") or row.get("user_input") or row.get("prompt")
    response = row.get("expected_response") or row.get("response") or ""
    if not question:
        for msg in row.get("messages") or []:
            if msg.get("role") == "user" and question is None:
                question = msg.get("content") or ""
            elif msg.get("role") == "assistant":
                response = msg.get("content") or response
        chosen = row.get("chosen_response") or {}
        if chosen.get("content"):
            response = chosen["content"]
    if not question:
        return None
    payload = {"tools": tools, "instruction": question}
    calls = parse_tool_calls(response)
    if calls:
        return _row("when2call", "act", tool_names, payload, {"calls": calls})
    behavior = str(row.get("behavior") or row.get("expected_behavior")
                   or row.get("label") or "").lower()
    if "cannot" in behavior or "decline" in behavior or "unable" in behavior:
        kind = "decline"
    elif behavior:
        kind = "ask"
    else:
        kind = _classify_when2call_text(response)
        if kind is None:
            return None
    q = response.strip() or ("現有工具無法完成這個請求。" if kind == "decline"
                             else "請補充資訊。")
    return _row("when2call", kind, tool_names, payload,
                {"ask": {"need": ["more_info"], "q": q}})


CONVERTERS = {"sgd": convert_sgd_row, "apigen_mt": convert_apigen_mt_row,
              "tw_function_call": convert_tw_row,
              "when2call": convert_when2call_row}


def build_mix(converted_by_source, quotas=None, seed=42):
    """Cap each source at its quota; report shortfalls (never backfill
    silently from another source — that would change the recipe)."""
    quotas = quotas or {k: v["quota"] for k, v in DATASETS.items()}
    rng = random.Random(seed)
    rows, report = [], {}
    for source, quota in quotas.items():
        pool = list(converted_by_source.get(source, []))
        rng.shuffle(pool)
        # When2Call balance guard: at most half ask/decline.
        if source == "when2call":
            acts = [r for r in pool if r["meta"]["kind"] == "act"]
            asks = [r for r in pool if r["meta"]["kind"] != "act"]
            take_ask = min(len(asks), quota // 2)
            pool = acts[:quota - take_ask] + asks[:take_ask]
            rng.shuffle(pool)
        taken = pool[:quota]
        rows.extend(taken)
        report[source] = {"quota": quota, "available": len(
            converted_by_source.get(source, [])), "taken": len(taken),
            "shortfall": quota - len(taken)}
    rng.shuffle(rows)
    return rows, report


def check_dataset(dataset_id, timeout=10):
    """Public HF metadata only; no credentials, no file downloads."""
    url = f"https://huggingface.co/api/datasets/{dataset_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "edge-agent-recipe-check"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return {"id": dataset_id, "reachable": True, "http_status": e.code,
                "gated_or_private": e.code in (401, 403)}
    except Exception as e:  # network unavailable etc. — report honestly
        return {"id": dataset_id, "reachable": False,
                "error": f"{type(e).__name__}: {e}"}
    card = data.get("cardData") or {}
    return {"id": dataset_id, "reachable": True, "http_status": 200,
            "gated": data.get("gated"), "private": data.get("private"),
            "license": card.get("license"), "sha": data.get("sha"),
            "downloads": data.get("downloads"),
            "files": len(data.get("siblings") or [])}


# ---------------------------------------------------------------- fetch
_UA = {"User-Agent": "edge-agent-external-fetch (public, unauthenticated)"}


def _get_json(url, timeout=60, retries=3):
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:  # transient network / 5xx: retry, then raise
            last = e
    raise last


def fetch_rows_pages(dataset_id, config, split, total_rows, n_pages, seed,
                     page=100):
    """Seeded page sampling via datasets-server rows API (public, no token).

    Page-aligned offsets sampled without replacement with Random(seed);
    returns (rows, offsets, num_rows_total_reported)."""
    starts = list(range(0, max(total_rows - page + 1, 1), page))
    offsets = random.Random(seed).sample(starts, min(n_pages, len(starts)))
    rows, reported = [], None
    for off in offsets:
        q = urllib.parse.urlencode({"dataset": dataset_id, "config": config,
                                    "split": split, "offset": off,
                                    "length": page})
        data = _get_json(f"https://datasets-server.huggingface.co/rows?{q}")
        reported = data.get("num_rows_total", reported)
        rows.extend(item["row"] for item in data.get("rows", []))
    return rows, offsets, reported


def _sgd_chunk(url, offset, chunk_bytes):
    req = urllib.request.Request(
        url, headers={**_UA, "Range": f"bytes={offset}-{offset + chunk_bytes - 1}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read()
    rows = []
    for line in body.split(b"\n")[1:-1]:  # complete lines only
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


class _Pool:
    """Per-source accounting: fetched -> valid pool -> kept, with reasons."""

    def __init__(self, source):
        self.source = source
        self.fetched = 0
        self.dropped = collections.Counter()
        self.pool = []          # valid converted rows (pre-quota)
        self._seen = set()

    def offer(self, converted, drop_reason=None):
        """converted None -> dropped[drop_reason]; else validate/dedup/length."""
        if converted is None:
            self.dropped[drop_reason or "no_call_or_parse_fail"] += 1
            return False
        ok, reason = validate_row(converted)
        if not ok:
            self.dropped[f"parse_fail:{reason}"] += 1
            return False
        key = (converted["messages"][1]["content"],
               converted["messages"][2]["content"])
        if key in self._seen:
            self.dropped["duplicate"] += 1
            return False
        self._seen.add(key)
        if estimate_tokens(converted) > MAX_EST_TOKENS:
            self.dropped["too_long_est"] += 1
            return False
        self.pool.append(converted)
        return True


def _length_stats(rows):
    if not rows:
        return {}
    est = sorted(estimate_tokens(r) for r in rows)
    return {"min": round(est[0], 1), "median": round(statistics.median(est), 1),
            "p90": round(est[int(len(est) * 0.9)], 1),
            "max": round(est[-1], 1),
            "mean": round(statistics.mean(est), 1)}


def fetch_mix(seed=42, log=print):
    """Fetch all four sources and build the exact-quota 2,000-row mix.

    Returns (rows, stats). Fallback rule: a quota that cannot be filled from
    its own source is filled from SGD/tw surplus valid rows and recorded in
    stats['deviations'] (meta.source stays the true source)."""
    meta = {s: check_dataset(info["id"], timeout=30)
            for s, info in DATASETS.items()}
    for s, m in meta.items():
        if m.get("gated") or m.get("private") or m.get("http_status") != 200:
            log(f"WARNING {s}: metadata {m}")
    pools, notes = {}, collections.defaultdict(list)
    fetch_info = {}

    # ---- SGD: seeded Range chunks of train.jsonl at the pinned revision
    sgd = _Pool("sgd")
    sha = meta["sgd"].get("sha")
    url = (f"https://huggingface.co/datasets/{DATASETS['sgd']['id']}"
           f"/resolve/{sha}/data/train.jsonl")
    req = urllib.request.Request(url, method="HEAD", headers=_UA)
    with urllib.request.urlopen(req, timeout=30) as resp:
        file_size = int(resp.headers["Content-Length"])
    chunk = 262144
    rng = random.Random(seed)
    offsets = [rng.randrange(0, file_size - chunk) for _ in range(360)]
    seen_ids, chunks_used, raw_lines = set(), 0, 0
    services_seen = collections.Counter()
    keep_domains = ("Calendar", "Messaging", "Alarm", "Events")
    while len(sgd.pool) < 880 and chunks_used < len(offsets):
        batch = offsets[chunks_used:chunks_used + 40]
        chunks_used += len(batch)
        with ThreadPoolExecutor(max_workers=8) as ex:
            chunks = list(ex.map(lambda o: _sgd_chunk(url, o, chunk), batch))
        for rows in chunks:
            raw_lines += len(rows)
            for row in rows:
                if row.get("dialogue_id") in seen_ids:
                    continue
                seen_ids.add(row.get("dialogue_id"))
                sgd.fetched += 1
                services_seen.update(row.get("services") or [])
                if not any(any(k in s for k in keep_domains)
                           for s in row.get("services") or []):
                    sgd.dropped["domain_filter"] += 1
                    continue
                sgd.offer(convert_sgd_row(row), "no_kept_service_call_or_request")
        log(f"sgd: chunks={chunks_used} fetched={sgd.fetched} "
            f"valid_pool={len(sgd.pool)}")
    pools["sgd"] = sgd
    fetch_info["sgd"] = {
        "method": "seeded HTTP Range chunks (datasets-server viewer 501 "
                  "for this repo) of data/train.jsonl, revision pinned",
        "split": "train", "file_size_bytes": file_size,
        "chunk_bytes": chunk, "chunks_fetched": chunks_used,
        "bytes_fetched": chunks_used * chunk,
        "raw_dialogue_lines_in_chunks": raw_lines,
        "services_seen_in_fetched": dict(services_seen.most_common())}
    absent = [d for d in keep_domains
              if not any(d in s for s in services_seen)]
    if absent:
        notes["sgd"].append(
            f"No {'/'.join(absent)} dialogues occur in the sampled train "
            "split; the domain filter effectively kept Calendar/Events.")

    # ---- APIGen-MT / tw / When2Call: seeded rows-API pages
    plan = [  # source, config, split, total, pages, seed offset
        ("apigen_mt", "dataset", "train", 5000, 8, 1),
        ("tw_function_call", "default", "train", 10000, 5, 2),
    ]
    apigen_leak = {"rows_checked": 0, "arg_values_not_in_first_user": 0,
                   "rows_with_any_leaked_arg": 0}
    for source, config, split, total, n_pages, seed_off in plan:
        rows, offs, reported = fetch_rows_pages(
            DATASETS[source]["id"], config, split, total, n_pages,
            seed + seed_off)
        pool = _Pool(source)
        pool.fetched = len(rows)
        for row in rows:
            converted = CONVERTERS[source](row)
            if source == "apigen_mt" and converted is not None:
                first_user = next((t.get("value", "") for t in
                                   row.get("conversations", [])
                                   if t.get("from") == "human"), "")
                calls = json.loads(converted["messages"][2]["content"])["calls"]
                leaked = [v for c in calls for v in c["args"].values()
                          if isinstance(v, str) and v and v not in first_user]
                apigen_leak["rows_checked"] += 1
                apigen_leak["arg_values_not_in_first_user"] += len(leaked)
                apigen_leak["rows_with_any_leaked_arg"] += bool(leaked)
            pool.offer(converted, "no_call_or_parse_fail")
        pools[source] = pool
        fetch_info[source] = {"method": "datasets-server rows API, seeded "
                                        "page sampling",
                              "config": config, "split": split,
                              "page_offsets": offs,
                              "num_rows_total_reported": reported}
        log(f"{source}: fetched={pool.fetched} valid_pool={len(pool.pool)} "
            f"dropped={dict(pool.dropped)}")
    notes["apigen_mt"].append(
        "Tools compacted to {name,params,required} signatures and policy "
        "text dropped (full schema+policy ~15k chars cannot fit 1,024 "
        "tokens); instruction includes all user turns before the first "
        "non-think call. Leakage check vs literal first-turn pairing: "
        f"{apigen_leak}.")

    # ---- When2Call: act from train_pref chosen, ask/decline from train_sft
    when = _Pool("when2call")
    when_fetch = {}
    for config, total, n_pages, seed_off, want in (
            ("train_pref", 9000, 4, 3, {"act"}),
            ("train_sft", 15000, 2, 4, {"ask", "decline"})):
        rows, offs, reported = fetch_rows_pages(
            DATASETS["when2call"]["id"], config, "train", total, n_pages,
            seed + seed_off)
        when.fetched += len(rows)
        when_fetch[config] = {"page_offsets": offs,
                              "num_rows_total_reported": reported}
        for row in rows:
            converted = convert_when2call_row(row)
            if converted is None:
                when.dropped["unclassified_or_direct_answer"] += 1
            elif converted["meta"]["kind"] not in want:
                when.dropped[f"kind_not_taken_from_{config}"] += 1
            else:
                when.offer(converted)
        log(f"when2call/{config}: fetched={len(rows)} "
            f"valid_pool={len(when.pool)} dropped={dict(when.dropped)}")
    pools["when2call"] = when
    fetch_info["when2call"] = {
        "method": "datasets-server rows API, seeded page sampling; act "
                  "from train_pref chosen_response, ask/decline from "
                  "train_sft; test split untouched",
        "configs": when_fetch}

    # ---- quota selection (stratified for when2call), then fallback fill
    deviations = []
    selected, surplus = {}, {}
    for i, (source, info) in enumerate(DATASETS.items()):
        pool = list(pools[source].pool)
        random.Random(seed * 1000 + i).shuffle(pool)
        if source == "when2call":
            by_kind = {k: [r for r in pool if r["meta"]["kind"] == k]
                       for k in ("act", "ask", "decline")}
            take = by_kind["act"][:100] + by_kind["ask"][:50] \
                + by_kind["decline"][:50]
            chosen = {id(r) for r in take}
            surplus[source] = [r for r in pool if id(r) not in chosen]
            if len(by_kind["act"]) < 100:
                deviations.append(
                    f"when2call act shortfall: only {len(by_kind['act'])} "
                    "valid act rows fetched (target 100).")
        else:
            take, surplus[source] = pool[:info["quota"]], pool[info["quota"]:]
        selected[source] = take
        pools[source].dropped["quota_cap"] += len(surplus[source])
        if len(take) < info["quota"]:
            deviations.append(
                f"{source} quota shortfall: {len(take)}/{info['quota']} "
                "from its own source.")
    rows = [r for source in DATASETS for r in selected[source]]
    total_target = sum(i["quota"] for i in DATASETS.values())
    if len(rows) < total_target:  # fallback: SGD surplus, then tw surplus
        for filler in ("sgd", "tw_function_call"):
            need = total_target - len(rows)
            if need <= 0:
                break
            fill = surplus[filler][:need]
            if fill:
                rows.extend(fill)
                selected[filler].extend(fill)
                pools[filler].dropped["quota_cap"] -= len(fill)
                deviations.append(
                    f"FALLBACK: filled {len(fill)} rows from {filler} "
                    "surplus (meta.source unchanged).")
    if len(rows) < total_target:
        deviations.append(
            f"TOTAL SHORTFALL: {len(rows)}/{total_target} even after "
            "SGD/tw fallback surplus.")
    random.Random(seed).shuffle(rows)

    sources_stats = {}
    for source, info in DATASETS.items():
        pool, kept = pools[source], selected[source]
        too_long = pool.dropped.get("too_long_est", 0)
        length_rate = too_long / pool.fetched if pool.fetched else 0
        if length_rate > 0.20:
            deviations.append(
                f"{source}: length-only drop rate {length_rate:.1%} of "
                "fetched exceeds 20% — revisit max_len before training.")
        sources_stats[source] = {
            "dataset_id": info["id"], "revision_sha": meta[source].get("sha"),
            "license": info["license"], "quota": info["quota"],
            "fetched": pool.fetched, "valid_pool": len(pool.pool),
            "kept_in_mix": len(kept),
            "dropped": dict(pool.dropped),
            "drop_rate_total": round(
                (pool.fetched - len(kept)) / pool.fetched, 4)
            if pool.fetched else None,
            "length_drop_rate_of_fetched": round(length_rate, 4),
            "kind_counts_kept": dict(collections.Counter(
                r["meta"]["kind"] for r in kept)),
            "est_tokens_kept": _length_stats(kept),
            "fetch": fetch_info[source], "notes": notes[source]}
    stats = {
        "seed": seed, "total_rows": len(rows), "total_target": total_target,
        "quotas": {s: i["quota"] for s, i in DATASETS.items()},
        "estimator": "chars/3 if >10% CJK chars else chars/4 over all "
                     f"message contents; drop estimated > {MAX_EST_TOKENS} "
                     "(conservative vs 1,024; real Gemma-tokenizer filter "
                     "still runs on-pod)",
        "kind_counts_total": dict(collections.Counter(
            r["meta"]["kind"] for r in rows)),
        "sources": sources_stats, "deviations": deviations,
        "when2call_access": {
            "gated": meta["when2call"].get("gated"),
            "private": meta["when2call"].get("private"),
            "license_metadata": meta["when2call"].get("license"),
            "finding": "Public unauthenticated access works (metadata + "
                       "rows API, no token); README: CC BY 4.0, 'ready "
                       "for commercial use'. Act examples exist in the "
                       "accessible train_pref config (chosen_response "
                       "<TOOLCALL>), so the 100-act balance guard is met "
                       "without touching the test split."},
        "license_notes": {
            "sgd": "CC BY-SA 4.0 — share-alike; do not publish converted "
                   "rows without checking obligations.",
            "apigen_mt": "CC BY-NC 4.0 — non-commercial only "
                         "(resume/research use).",
            "tw_function_call": "CC BY 4.0 — attribution.",
            "when2call": "CC BY 4.0 — attribution."},
        "access": "public unauthenticated only; no HF token used",
    }
    return rows, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="verify public HF metadata/access for all sources")
    ap.add_argument("--fetch", action="store_true",
                    help="fetch + convert all sources, write the 2,000-row "
                         "mix and stats (public unauthenticated access)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/external_mix2000.jsonl")
    ap.add_argument("--stats", default="data/external_mix_stats.json")
    args = ap.parse_args()
    if args.check:
        for source, info in DATASETS.items():
            print(json.dumps({"source": source, **check_dataset(info["id"])},
                             ensure_ascii=False))
    elif args.fetch:
        rows, stats = fetch_mix(seed=args.seed)
        out, stats_path = Path(args.out), Path(args.stats)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                              encoding="utf-8")
        print(json.dumps({"rows": len(rows), "out": str(out),
                          "stats": str(stats_path),
                          "kind_counts": stats["kind_counts_total"],
                          "deviations": stats["deviations"]},
                         ensure_ascii=False))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
