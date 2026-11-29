#!/usr/bin/env python3
"""Focused CPU unit tests for vllm-a100-climber harness and leak-checker utilities."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness import (
    check_ptx_nonregression,
    cupti_bench_template,
    eval_inkling2_correctness,
    rank_kernels,
)
from tools import check_leaks


class TestCheckLeaksWorktree(unittest.TestCase):
    def test_resolve_env_file_falls_back_to_main_checkout_from_worktree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            main_repo = td_path / "main-repo"
            wt_repo = td_path / "linked-wt"
            main_repo.mkdir()
            subprocess.run(["git", "-C", str(main_repo), "init", "-q"], check=True)
            subprocess.run(
                ["git", "-C", str(main_repo), "config", "user.name", "Test"], check=True
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(main_repo),
                    "config",
                    "user.email",
                    "test@users.noreply.github.com",
                ],
                check=True,
            )
            (main_repo / "README.md").write_text("hi\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(main_repo), "add", "README.md"], check=True)
            subprocess.run(
                ["git", "-C", str(main_repo), "commit", "-q", "-m", "init"], check=True
            )
            (main_repo / ".env").write_text(
                "CLIMBER_PRIVATE_TERMS=secret-token-xyz\n", encoding="utf-8"
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(main_repo),
                    "worktree",
                    "add",
                    "-q",
                    "-b",
                    "wt-branch",
                    str(wt_repo),
                ],
                check=True,
            )

            self.assertFalse((wt_repo / ".env").exists())
            resolved = check_leaks.resolve_env_file(wt_repo)
            self.assertEqual(resolved.resolve(), (main_repo / ".env").resolve())
            needles = check_leaks.collect_needles(check_leaks.read_env(resolved))
            self.assertIn("secret-token-xyz", needles)


class TestUntouchedSassCompare(unittest.TestCase):
    def test_strip_ptx_debug_removes_comments_and_debug_sections(self) -> None:
        raw = "\n".join(
            [
                "// generated comment",
                ".version 8.0",
                ".file 1 \"foo.py\"",
                ".loc 1 10 0",
                "mov.u32 %r1, %tid.x;",
                ".section .debug_info {",
                "  .b8 0x01;",
                "}",
            ]
        )
        self.assertEqual(
            check_ptx_nonregression.strip_ptx_debug(raw),
            ".version 8.0\nmov.u32 %r1, %tid.x;",
        )

    def test_compare_untouched_sass_detects_identical_and_divergent_cases(self) -> None:
        def fake_compile(fn, sig, cexpr, arch, options=None):
            tag = f"{fn}_{cexpr['tag']}"
            return ("ptxhash", 4096, f"// ptx {tag}")

        def fake_check_output(cmd, **kwargs):
            if cmd[0] == "ptxas":
                return "ptxas info : Used 64 registers, 0 bytes spill stores, 0 bytes spill loads"
            cubin = Path(cmd[-1])
            ptx_text = cubin.with_suffix(".ptx").read_text(encoding="utf-8")
            if "cand_changed" in ptx_text:
                return "/*0000*/ FFMA R1, R2, R3, R4 ; /* changed */\n"
            return "/*0000*/ FADD R1, R2, R3 ; /* same */\n"

        with (
            mock.patch.object(
                check_ptx_nonregression, "compile_ptx_sha256", side_effect=fake_compile
            ),
            mock.patch.object(
                check_ptx_nonregression.subprocess,
                "check_output",
                side_effect=fake_check_output,
            ),
        ):
            diffs, all_eq = check_ptx_nonregression.compare_untouched_sass(
                "base",
                "cand",
                [
                    ("window_zero", {"x": "*bf16"}, {"tag": "same"}, None),
                    ("head_128", {"x": "*bf16"}, {"tag": "changed"}, None),
                ],
                arch=80,
            )

        self.assertFalse(all_eq)
        self.assertTrue(diffs[0].sass_identical)
        self.assertFalse(diffs[1].sass_identical)
        self.assertEqual(diffs[0].base_regs, 64)
        self.assertEqual(diffs[0].cand_spills, (0, 0))


class TestPrefixCacheSiblingRaceCheck(unittest.TestCase):
    def test_check_prefix_cache_flags_same_step_sibling_divergence(self) -> None:
        call_payloads: list[dict] = []

        def fake_post_json(url: str, payload: dict, timeout: int = 300) -> dict:
            call_payloads.append(payload)
            if isinstance(payload["prompt"], list):
                return {
                    "choices": [
                        {"index": 0, "text": " 399", "logprobs": {"token_logprobs": [-0.01]}},
                        {"index": 1, "text": " 399", "logprobs": {"token_logprobs": [-0.01]}},
                        {"index": 2, "text": " 401", "logprobs": {"token_logprobs": [-0.42]}},
                        {"index": 3, "text": " 399", "logprobs": {"token_logprobs": [-0.01]}},
                    ]
                }
            if str(payload["prompt"]).startswith("Batch-"):
                return {
                    "choices": [
                        {"index": 0, "text": " 399", "logprobs": {"token_logprobs": [-0.01]}}
                    ]
                }
            return {"choices": [{"text": " 391"}]}

        metrics_seq = iter([100.0, 740.0])

        with (
            mock.patch.object(
                eval_inkling2_correctness, "post_json", side_effect=fake_post_json
            ),
            mock.patch.object(
                eval_inkling2_correctness,
                "_get_metric",
                side_effect=lambda *_: next(metrics_seq),
            ),
        ):
            res = eval_inkling2_correctness.check_prefix_cache(
                "http://127.0.0.1:8000", "inkling-2-mini", sibling_copies=4
            )

        self.assertTrue(res["exact_match"])
        self.assertTrue(res["has_391"])
        self.assertEqual(res["prefix_cache_hit_tokens_delta"], 640.0)
        self.assertEqual(res["same_step_sibling_count"], 4)
        self.assertFalse(res["same_step_all_identical"])
        self.assertFalse(res["same_step_matches_solo"])
        self.assertFalse(res["same_step_all_logprobs_identical"])
        self.assertFalse(res["same_step_all_has_399"])
        self.assertIsInstance(call_payloads[2]["prompt"], list)
        self.assertEqual(len(call_payloads[2]["prompt"]), 4)
        self.assertIn("cache_salt", call_payloads[3])

    def test_check_prefix_cache_passes_when_siblings_and_solo_match(self) -> None:
        def fake_post_json(url: str, payload: dict, timeout: int = 300) -> dict:
            if isinstance(payload["prompt"], list):
                return {
                    "choices": [
                        {"index": i, "text": " 399", "logprobs": {"token_logprobs": [-0.005]}}
                        for i in range(4)
                    ]
                }
            if str(payload["prompt"]).startswith("Batch-"):
                return {
                    "choices": [
                        {"index": 0, "text": " 399", "logprobs": {"token_logprobs": [-0.005]}}
                    ]
                }
            return {"choices": [{"text": " 391"}]}

        with (
            mock.patch.object(
                eval_inkling2_correctness, "post_json", side_effect=fake_post_json
            ),
            mock.patch.object(
                eval_inkling2_correctness, "_get_metric", side_effect=[0.0, 512.0]
            ),
        ):
            res = eval_inkling2_correctness.check_prefix_cache(
                "http://127.0.0.1:8000", "inkling-2-mini", sibling_copies=4
            )

        self.assertTrue(res["same_step_all_identical"])
        self.assertTrue(res["same_step_matches_solo"])
        self.assertTrue(res["same_step_all_logprobs_identical"])
        self.assertTrue(res["same_step_solo_logprobs_identical"])
        self.assertTrue(res["same_step_all_has_399"])


class TestRankKernelsAndRotatingGraph(unittest.TestCase):
    def test_rank_kernels_summarize_file_computes_amdahl_shares(self) -> None:
        sample = {
            "span_us": 250.0,
            "busy_us": 200.0,
            "kernels": [
                {"name": "attn_decode", "calls": 4, "time_us": 150.0, "example": "sm80_attn"},
                {"name": "rmsnorm", "calls": 8, "time_us": 50.0, "example": "norm_bf16"},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "decode_c16_8k.rank0.kernels.json"
            p.write_text(json.dumps(sample), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rank_kernels.summarize_file(str(p))
            out = buf.getvalue()

        self.assertIn("Case: `decode_c16_8k` (sum_kernels=200.0 us", out)
        self.assertIn("| 1 | `attn_decode` | 4 | 150.0 | 75.0% | 37.50 |", out)
        self.assertIn("| 2 | `rmsnorm` | 8 | 50.0 | 25.0% | 6.25 |", out)

    def test_plan_rotating_replicas_exceeds_a100_l2_footprint(self) -> None:
        reps, calls = cupti_bench_template.plan_rotating_replicas(
            16 * 1024 * 1024, min_l2_flush_bytes=256 * 1024 * 1024, min_calls_per_graph=8
        )
        self.assertEqual(reps, 16)
        self.assertEqual(calls, 16)

        reps_big, calls_big = cupti_bench_template.plan_rotating_replicas(
            128 * 1024 * 1024, min_l2_flush_bytes=256 * 1024 * 1024, min_calls_per_graph=8
        )
        self.assertEqual(reps_big, 2)
        self.assertEqual(calls_big, 8)

    def test_bench_rotating_cuda_graph_interleaved_abba_order(self) -> None:
        replay_order: list[str] = []

        class FakeGraph:
            def __init__(self) -> None:
                self.tag = "unset"

            def replay(self) -> None:
                replay_order.append(self.tag)

        @contextlib.contextmanager
        def fake_graph_ctx(g: FakeGraph):
            yield g

        class FakeEvent:
            def __init__(self, enable_timing: bool = False) -> None:
                self._tag = "base"

            def record(self) -> None:
                if replay_order:
                    self._tag = replay_order[-1]

            def synchronize(self) -> None:
                pass

            def elapsed_time(self, end_event: FakeEvent) -> float:
                # 8 calls per graph: base = 0.080 ms (10 us/call), cand = 0.040 ms (5 us/call)
                return 0.080 if end_event._tag == "base" else 0.040

        fake_cuda = types.SimpleNamespace(
            synchronize=lambda: None,
            CUDAGraph=FakeGraph,
            graph=fake_graph_ctx,
            Event=FakeEvent,
            get_device_properties=lambda _: types.SimpleNamespace(name="NVIDIA A100 80GB PCIe"),
        )
        fake_torch = types.SimpleNamespace(Tensor=type("DummyTensor", (), {}), cuda=fake_cuda)

        created_graphs: list[FakeGraph] = []
        orig_ctor = FakeGraph

        def tagged_graph_ctor() -> FakeGraph:
            g = orig_ctor()
            g.tag = "base" if not created_graphs else "cand"
            created_graphs.append(g)
            return g

        fake_cuda.CUDAGraph = tagged_graph_ctor

        with mock.patch.object(cupti_bench_template, "torch", fake_torch):
            res = cupti_bench_template.bench_rotating_cuda_graph(
                make_inputs=lambda: {"slot": object()},
                base_fn=lambda _: None,
                cand_fn=lambda _: None,
                warmup=1,
                rounds=4,
                bytes_per_call=64 * 1024 * 1024,
                min_calls_per_graph=8,
                label="test_gemm",
            )

        self.assertEqual(replay_order, ["base", "cand", "cand", "base", "base", "cand", "cand", "base"])
        self.assertAlmostEqual(res["base"]["median_us"], 10.0)
        self.assertAlmostEqual(res["cand"]["median_us"], 5.0)
        self.assertAlmostEqual(res["speedup"], 2.0)


class TestBenchServeInterleavedScript(unittest.TestCase):
    def test_bash_syntax_and_cache_salt_default(self) -> None:
        script = REPO_ROOT / "harness/bench_serve_interleaved.sh"
        subprocess.run(["bash", "-n", str(script)], check=True)
        txt = script.read_text(encoding="utf-8")
        self.assertIn('ISOLATE_RUN_PREFIX_CACHE="${ISOLATE_RUN_PREFIX_CACHE:-${USE_CACHE_SALT:-1}}"', txt)
        self.assertIn("--extra-body", txt)
        self.assertIn("prefix_cache_hits_delta", txt)
        self.assertIn("queries_delta", txt)


if __name__ == "__main__":
    unittest.main()
