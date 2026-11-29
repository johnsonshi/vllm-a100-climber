#!/usr/bin/env python3
"""Inkling 2 Mini correctness & edge-case suite against a running OpenAI-compatible vLLM server.

Checks:
  1. Fixed-prefix logprob dump / comparison vs baseline JSON.
  2. Greedy reproducibility & prefix-caching hit consistency.
  3. Long-context Needle-in-a-Haystack (32K and 64K tokens).
  4. DSpark acceptance length from Prometheus /metrics (when DSpark is active).
  5. Reasoning + tool-calling + synthetic multimodal image smoke test.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def post_json(url: str, payload: dict, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_text(url: str, timeout: int = 30) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


FIXED_PROMPTS = [
    "Explain in three short sentences why matrix tiling improves GPU SRAM reuse.",
    "Write a Python function `merge_intervals(intervals)` that merges overlapping intervals and handles empty input.",
    "Solve step by step: A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?",
    "List the first 12 Fibonacci numbers starting from 0, 1, separated by commas.",
]


TEACHER_FORCED_PASSAGES = [
    (
        "PagedAttention partitions each sequence's key-value cache into fixed-size blocks "
        "that need not be contiguous in physical GPU memory. A block table maps logical "
        "block indices to physical slots, eliminating internal fragmentation and enabling "
        "copy-on-write prefix sharing across concurrent requests."
    ),
    (
        "On NVIDIA Ampere SM80 GPUs, each Streaming Multiprocessor provides 65,536 32-bit "
        "registers and up to 164 KB of shared memory. Keeping register usage below 128 per "
        "thread doubles warp occupancy and hides global memory latency during long-context "
        "attention decode."
    ),
    (
        "In a looped transformer, the middle core layers execute multiple passes per token "
        "using shared weights while maintaining independent KV caches per pass. A rank-64 "
        "gated controller blends messages from the previous pass's attention-residual blocks "
        "into the current pass's streams."
    ),
    (
        "FP8 E4M3FN represents finite values up to 448 with four exponent bits and three "
        "mantissa bits, reserving only 0x7F and 0xFF for NaN. Halving KV cache storage from "
        "BF16 to E4M3 increases concurrent long-context request capacity while keeping "
        "quantization error bounded."
    ),
]


def _get_metric(base_url: str, metric: str) -> float | None:
    try:
        raw = get_text(f"{base_url}/metrics")
        m = re.search(
            rf"^{re.escape(metric)}(?:_total)?(?:\{{[^}}]*\}})?\s+([0-9eE.+-]+)",
            raw,
            re.M,
        )
        return float(m.group(1)) if m else None
    except Exception:
        return None


def check_logprobs_and_greedy(base_url: str, model: str) -> dict:
    results = []
    for idx, prompt in enumerate(FIXED_PROMPTS):
        resp = post_json(
            f"{base_url}/v1/completions",
            {
                "model": model,
                "prompt": prompt,
                "max_tokens": 64,
                "temperature": 0.0,
                "logprobs": 1,
                "echo": True,
            },
        )
        choice = resp["choices"][0]
        lp = choice.get("logprobs") or {}
        toks = lp.get("tokens") or []
        tok_lps = lp.get("token_logprobs") or []
        results.append(
            {
                "id": idx,
                "text": choice["text"],
                "tokens": toks,
                "token_logprobs": tok_lps,
            }
        )

    tf_results = []
    all_nll = []
    for idx, passage in enumerate(TEACHER_FORCED_PASSAGES):
        resp = post_json(
            f"{base_url}/v1/completions",
            {
                "model": model,
                "prompt": passage,
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": 1,
                "echo": True,
            },
        )
        lp = resp["choices"][0].get("logprobs") or {}
        # Drop the first token (None) and the 1 generated token at the end.
        ptoks = (lp.get("tokens") or [])[:-1]
        plps = (lp.get("token_logprobs") or [])[:-1]
        valid_lps = [float(x) for x in plps if x is not None]
        all_nll.extend(-x for x in valid_lps)
        tf_results.append({"id": idx, "num_tokens": len(valid_lps), "prompt_logprobs": valid_lps})
    ppl = math.exp(sum(all_nll) / len(all_nll)) if all_nll else 0.0
    return {
        "fixed_prompts": results,
        "teacher_forced": {"ppl": ppl, "num_tokens": len(all_nll), "passages": tf_results},
    }


def check_prefix_cache(base_url: str, model: str, sibling_copies: int = 4) -> dict:
    shared_prefix = (
        "You are a precise systems engineering assistant. "
        + " ".join(f"Section {i}: cache coherence and memory bandwidth matter." for i in range(60))
        + "\nQuestion: "
    )
    q = shared_prefix + "What is 17 * 23? Answer with just the number."
    r1 = post_json(
        f"{base_url}/v1/completions",
        {"model": model, "prompt": q, "max_tokens": 16, "temperature": 0.0},
    )["choices"][0]["text"]
    hits_before = _get_metric(base_url, "vllm:prefix_cache_hits")
    r2 = post_json(
        f"{base_url}/v1/completions",
        {"model": model, "prompt": q, "max_tokens": 16, "temperature": 0.0},
    )["choices"][0]["text"]
    hits_after = _get_metric(base_url, "vllm:prefix_cache_hits")
    hit_delta = (
        (hits_after - hits_before)
        if (hits_before is not None and hits_after is not None)
        else None
    )

    # Same-step sibling prefix check: submit identical cold copies in one batch to catch
    # in-place state races (e.g., short-conv tap read/write hazards like vllm#70473),
    # then compare all copies both against each other and against a solo execution.
    nonce = uuid.uuid4().hex[:8]
    sibling_q = (
        f"Batch-{nonce}: "
        + shared_prefix
        + "What is 19 * 21? Answer with just the number."
    )
    sib_resp = post_json(
        f"{base_url}/v1/completions",
        {
            "model": model,
            "prompt": [sibling_q] * sibling_copies,
            "max_tokens": 16,
            "temperature": 0.0,
            "logprobs": 1,
        },
    )
    sib_choices = sorted(
        enumerate(sib_resp["choices"]), key=lambda item: item[1].get("index", item[0])
    )
    sib_texts = [c["text"] for _, c in sib_choices]
    sib_lps = [
        (c.get("logprobs") or {}).get("token_logprobs")
        for _, c in sib_choices
    ]
    sib_all_identical = len(set(sib_texts)) == 1 and len(sib_texts) == sibling_copies
    sib_all_has_399 = len(sib_texts) == sibling_copies and all("399" in t for t in sib_texts)
    sib_all_lps_identical = (
        all(lp == sib_lps[0] for lp in sib_lps[1:]) if sib_lps and sib_lps[0] is not None else True
    )

    solo_payload = {
        "model": model,
        "prompt": sibling_q,
        "max_tokens": 16,
        "temperature": 0.0,
        "logprobs": 1,
        "cache_salt": f"solo-{nonce}",
    }
    try:
        solo_resp = post_json(f"{base_url}/v1/completions", solo_payload)
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 422):
            solo_payload.pop("cache_salt", None)
            solo_resp = post_json(f"{base_url}/v1/completions", solo_payload)
        else:
            raise
    solo_choice = solo_resp["choices"][0]
    solo_text = solo_choice["text"]
    solo_lps = (solo_choice.get("logprobs") or {}).get("token_logprobs")
    matches_solo = sib_all_identical and sib_texts[0] == solo_text
    matches_solo_lps = (
        (sib_all_lps_identical and sib_lps[0] == solo_lps)
        if (sib_lps and sib_lps[0] is not None and solo_lps is not None)
        else matches_solo
    )

    return {
        "cold_text": r1,
        "warm_text": r2,
        "exact_match": r1 == r2,
        "has_391": ("391" in r1 and "391" in r2),
        "prefix_cache_hit_tokens_delta": hit_delta,
        "same_step_sibling_count": sibling_copies,
        "same_step_sibling_texts": sib_texts,
        "same_step_solo_text": solo_text,
        "same_step_all_identical": sib_all_identical,
        "same_step_matches_solo": matches_solo,
        "same_step_all_logprobs_identical": sib_all_lps_identical,
        "same_step_solo_logprobs_identical": matches_solo_lps,
        "same_step_all_has_399": sib_all_has_399,
    }


def check_niah(base_url: str, model: str, target_chars_list: list[int]) -> list[dict]:
    out = []
    for idx, target_chars in enumerate(target_chars_list):
        needle_code = f"ORBIT-{4829 + idx * 117}"
        filler = "The quick brown fox monitors GPU memory throughput across distributed nodes. "
        half = max(1, (target_chars // 2) // len(filler))
        haystack = (
            filler * half
            + f"\nIMPORTANT SECRET PASSKEY: {needle_code}.\n"
            + filler * half
            + "\nWhat is the IMPORTANT SECRET PASSKEY mentioned above? Reply with only the passkey."
        )
        resp = post_json(
            f"{base_url}/v1/completions",
            {
                "model": model,
                "prompt": haystack + "\nPasskey:",
                "max_tokens": 32,
                "temperature": 0.0,
            },
            timeout=600,
        )
        text = resp["choices"][0].get("text") or ""
        out.append(
            {
                "approx_chars": len(haystack),
                "prompt_tokens": resp.get("usage", {}).get("prompt_tokens"),
                "needle": needle_code,
                "passed": needle_code in text,
                "reply": text.strip()[:120],
            }
        )
    return out


def check_dspark_metrics(base_url: str) -> dict:
    raw = get_text(f"{base_url}/metrics")
    vals = {}
    for metric in (
        "vllm:spec_decode_num_drafts",
        "vllm:spec_decode_num_draft_tokens",
        "vllm:spec_decode_num_accepted_tokens",
    ):
        m = re.search(rf"^{re.escape(metric)}(?:_total)?(?:\{{[^}}]*\}})?\s+([0-9eE.+-]+)", raw, re.M)
        if m:
            vals[metric] = float(m.group(1))
    drafts = vals.get("vllm:spec_decode_num_drafts", 0.0)
    accepted = vals.get("vllm:spec_decode_num_accepted_tokens", 0.0)
    if drafts > 0:
        vals["mean_acceptance_length"] = 1.0 + accepted / drafts
    return vals


def check_multimodal_and_tools(base_url: str, model: str) -> dict:
    # Tool calling smoke
    tool_resp = post_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": "What is the weather in Seattle?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "max_tokens": 128,
            "temperature": 0.0,
        },
    )
    tool_msg = tool_resp["choices"][0]["message"]
    has_tool_call = bool(tool_msg.get("tool_calls"))

    # Tiny valid 64x64 red PNG multimodal smoke (if PIL available)
    mm_ok = None
    mm_reply = ""
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (220, 20, 20)).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        mm_resp = post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What dominant color is this solid image? One word."},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        ],
                    }
                ],
                "max_tokens": 256,
                "temperature": 0.0,
                "chat_template_kwargs": {"reasoning_effort": "none"},
            },
        )
        msg = mm_resp["choices"][0]["message"]
        mm_reply = ((msg.get("content") or "") + " " + (msg.get("reasoning") or msg.get("reasoning_content") or "")).strip()
        mm_ok = "red" in mm_reply.lower()
    except Exception as e:
        mm_reply = f"skipped/error: {e}"

    return {"tool_call_ok": has_tool_call, "mm_ok": mm_ok, "mm_reply": mm_reply[:80]}


def compare_baseline(cur: dict, base_path: Path) -> dict:
    base = json.loads(base_path.read_text())
    tf_diffs = []
    for c, b in zip(
        cur.get("teacher_forced", {}).get("passages", []),
        base.get("teacher_forced", {}).get("passages", []),
    ):
        n = min(len(c["prompt_logprobs"]), len(b["prompt_logprobs"]))
        for i in range(n):
            tf_diffs.append(abs(c["prompt_logprobs"][i] - b["prompt_logprobs"][i]))
    greedy_matches = 0
    for c, b in zip(cur["fixed_prompts"], base["fixed_prompts"]):
        if c["text"] == b["text"]:
            greedy_matches += 1
    out = {
        "greedy_exact_matches": f"{greedy_matches}/{len(cur['fixed_prompts'])}",
        "teacher_forced_tokens": len(tf_diffs),
        "teacher_forced_max_abs_logprob_diff": max(tf_diffs) if tf_diffs else 0.0,
        "teacher_forced_mean_abs_logprob_diff": (sum(tf_diffs) / len(tf_diffs)) if tf_diffs else 0.0,
    }
    if "teacher_forced" in base and "teacher_forced" in cur:
        out["base_ppl"] = base["teacher_forced"]["ppl"]
        out["cand_ppl"] = cur["teacher_forced"]["ppl"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default=None)
    ap.add_argument("--niah-chars", default="120000,240000")
    ap.add_argument("--strict-same-step-siblings", action="store_true")
    args = ap.parse_args()

    chars = [int(x) for x in args.niah_chars.split(",") if x.strip()]
    report: dict = {}
    report.update(check_logprobs_and_greedy(args.base_url, args.model))
    report["prefix_cache"] = check_prefix_cache(args.base_url, args.model)
    report["niah"] = check_niah(args.base_url, args.model, chars)
    report["multimodal_and_tools"] = check_multimodal_and_tools(args.base_url, args.model)
    report["dspark_metrics"] = check_dspark_metrics(args.base_url)
    if args.compare:
        report["vs_baseline"] = compare_baseline(report, Path(args.compare))

    Path(args.out).write_text(json.dumps(report, indent=2))
    summary = {k: v for k, v in report.items() if k not in ("fixed_prompts", "teacher_forced")}
    summary["teacher_forced_ppl"] = report["teacher_forced"]["ppl"]
    summary["teacher_forced_tokens"] = report["teacher_forced"]["num_tokens"]
    print(json.dumps(summary, indent=2))
    if not all(n["passed"] for n in report["niah"]):
        sys.exit("NIAH FAILED")
    if not report["prefix_cache"]["has_391"]:
        sys.exit("PREFIX CACHE SANITY FAILED")
    if not (
        report["prefix_cache"]["same_step_all_identical"]
        and report["prefix_cache"]["same_step_matches_solo"]
        and report["prefix_cache"]["same_step_all_has_399"]
    ):
        msg = "SAME-STEP SIBLING PREFIX MISMATCH (potential in-place state race)"
        if args.strict_same_step_siblings:
            sys.exit(msg)
        print(f"WARNING: {msg}", file=sys.stderr)


if __name__ == "__main__":
    main()
