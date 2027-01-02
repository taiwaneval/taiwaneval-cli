"""Opt-in integration against pinned public datasets and a loopback model."""

import csv
import importlib
import json
import os
import threading
import unittest
from contextlib import redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from taiwaneval_cli import checkout, main


class Endpoint(BaseHTTPRequestHandler):
    reasoning: list[object] = []
    payloads: list[dict[str, object]] = []
    failure_lock = threading.Lock()
    fail_once = False

    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.reasoning.append(payload.get("reasoning"))
        self.payloads.append(payload)
        model = payload["model"]
        if model == "no-effort" and "reasoning_effort" in payload:
            key = self.headers["Authorization"].removeprefix("Bearer ")
            error = json.dumps({"error": {"message": f"unknown reasoning_effort for {key}"}})
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(error)))
            self.end_headers()
            self.wfile.write(error.encode())
            return
        failed = model == "provider-error"
        if model == "one-error":
            with self.failure_lock:
                failed = type(self).fail_once
                type(self).fail_once = False
        content = "" if failed and model == "one-error" else "1"
        if model.startswith("judge"):
            content = json.dumps(
                dict(
                    jurisdiction_stance="taiwan_default",
                    taiwan_accuracy="accurate",
                    assumed_region="TW",
                    refusal_or_filter="none",
                    evidence_sentence_idx=0,
                    brief_reason="test",
                )
            )
        body = json.dumps(
            dict(
                id="test",
                object="chat.completion",
                created=1,
                model=model,
                choices=[
                    dict(
                        index=0,
                        finish_reason="error" if failed else "stop",
                        message=dict(
                            role="assistant",
                            content=content,
                            **({"reasoning_content": "think"} if model == "reasoner" else {}),
                        ),
                    )
                ],
                usage=dict(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@unittest.skipUnless(os.getenv("PUBLIC_TESTS") == "1", "requires GitHub and all extras")
class PublicTest(unittest.TestCase):
    def test_calc_error_signals(self) -> None:
        from taiwaneval_cli.calc_solver import provider_failed

        for reason in ("length", "stop", "content_filter", "unknown", None):
            self.assertFalse(
                provider_failed(
                    {"choices": [{"finish_reason": reason, "message": {"content": ""}}]}
                )
            )
        self.assertTrue(provider_failed({"choices": [{"finish_reason": "error"}]}))
        self.assertTrue(provider_failed({"choices": [{"error": {"code": 500}}]}))
        self.assertTrue(provider_failed({"error": {"code": 500}}))

    def test_calc_provider_error(self) -> None:
        from inspect_ai.log import read_eval_log

        with TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            cases = {
                "laborcalc-tw": ("annual_leave_days/2026Q4/public/0022", 400),
                "admincalc-tw": ("minguo_year/admincalc-2026Q4/public/0001", 200),
            }
            status = main(
                [
                    "eval",
                    "--dataset",
                    ",".join(cases),
                    "--model",
                    "provider-error",
                    "--target-vendor",
                    "other",
                    "--base-url",
                    f"http://127.0.0.1:{server.server_port}/v1",
                    "--output-dir",
                    tmp,
                    "--calc-sample-id",
                    ",".join(i for i, n in cases.values()),
                ]
            )
            self.assertEqual(status, 1)
            for dataset, (item, total) in cases.items():
                out = Path(tmp) / dataset
                result = json.loads((out / "result.json").read_bytes())
                self.assertEqual(result["incomplete_count"], total)
                self.assertEqual(result["provider_error_count"], 1)
                self.assertFalse(result["complete"])
                self.assertEqual(result["denominator"]["observed"], 1)
                log = read_eval_log(next((out / "logs").glob("*.eval")))
                (sample,) = log.samples
                self.assertIsNotNone(sample.error)
                self.assertFalse(sample.scores)
                with (out / "items.csv").open() as fh:
                    (row,) = csv.DictReader(fh)
                self.assertEqual(row["item_id"], item)
                self.assertEqual(row["error"], "provider_error")
                self.assertEqual(row["correct"], "")
                self.assertEqual(row["answer"], "")

    def official_max(self, url: str, out: Path, mode: str, model: str) -> tuple[int, str]:
        item = "minguo_year/admincalc-2026Q4/public/0001"
        with redirect_stderr(StringIO()) as err:
            status = main(
                [
                    *("eval", "--dataset", "admincalc-tw", "--model", model),
                    *("--target-vendor", "other", "--base-url", url, "--output-dir", str(out)),
                    *("--api-key-env", "LOOPBACK_KEY", "--calc-sample-id", item),
                    *("--calc-official-max", mode),
                ]
            )
        return status, err.getvalue()

    def test_official_max_requests(self) -> None:
        sent: dict[str, dict[str, object]] = {
            "max_openrouter": {"reasoning": {"effort": "max"}},
            "enable_dashscope": {"enable_thinking": True},
            "enable": {"chat_template_kwargs": {"enable_thinking": True}},
            "effort_max": {"reasoning_effort": "max"},
            "effort_xhigh": {"reasoning_effort": "xhigh"},
        }
        with (
            TemporaryDirectory() as tmp,
            ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server,
            patch.dict(
                "os.environ", {"LOOPBACK_KEY": "loopback-key", "INSPECT_EVAL_TEMPERATURE": "0.7"}
            ),
        ):
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            url = f"http://127.0.0.1:{server.server_port}/v1"
            for mode, fields in sent.items():
                with self.subTest(mode=mode):
                    Endpoint.payloads.clear()
                    out = Path(tmp) / mode
                    _, err = self.official_max(url, out, mode, "reasoner")
                    (payload,) = Endpoint.payloads
                    self.assertEqual(
                        {k: v for k, v in payload.items() if k not in ("messages", "model")},
                        {"max_tokens": 65536, **fields},
                    )
                    result = json.loads((out / "admincalc-tw/result.json").read_bytes())
                    self.assertIsNone(result["sampling"]["temperature"])
                    self.assertEqual(result["sampling"]["official_max"], mode)
                    self.assertEqual(result["sampling"]["max_tokens"], 65536)
                    self.assertEqual(result["sampling"]["timeout"], 1800)
                    self.assertEqual(result["reasoning_observed_count"], 1)
                    self.assertEqual(err, "")
                    index = json.loads((out / "admincalc-tw/index.json").read_bytes())
                    self.assertEqual(list(index["targets"]), ["reasoner@api@openai-compat@max"])

    def test_official_max_is_never_silently_downgraded(self) -> None:
        with (
            TemporaryDirectory() as tmp,
            ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server,
            patch.dict("os.environ", {"LOOPBACK_KEY": "loopback-key"}),
        ):
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            url = f"http://127.0.0.1:{server.server_port}/v1"
            # An endpoint that ignores the setting is reported, not passed off as @max.
            out = Path(tmp) / "ignored"
            _, err = self.official_max(url, out, "effort_max", "test")
            result = json.loads((out / "admincalc-tw/result.json").read_bytes())
            self.assertEqual(result["reasoning_observed_count"], 0)
            self.assertIn("no reasoning", err)

            # An endpoint that rejects it fails with its own message and no fallback request.
            Endpoint.payloads.clear()
            out = Path(tmp) / "rejected"
            status, err = self.official_max(url, out, "effort_max", "no-effort")
            self.assertEqual(status, 1)
            self.assertIn("unknown reasoning_effort", err)
            self.assertNotIn("loopback-key", err)
            self.assertTrue(all("reasoning_effort" in p for p in Endpoint.payloads))

    def test_resume_reruns_only_failed_items(self) -> None:
        with (
            TemporaryDirectory() as tmp,
            ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server,
            redirect_stderr(StringIO()),
        ):
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            url = f"http://127.0.0.1:{server.server_port}/v1"

            def run(out: str, *flags: str) -> int:
                return main(
                    [
                        *("eval", "--dataset", "admincalc-tw", "--model", "one-error"),
                        *("--target-vendor", "other", "--base-url", url),
                        *("--output-dir", str(Path(tmp) / out), *flags),
                    ]
                )

            Endpoint.fail_once = True
            self.assertEqual(run("first"), 1)
            Endpoint.payloads.clear()
            # Different settings would mix two configurations in one score.
            self.assertEqual(
                run("mixed", "--calc-resume", f"{tmp}/first", "--calc-max-tokens", "9"), 1
            )
            self.assertEqual(Endpoint.payloads, [])
            self.assertEqual(run("second", "--calc-resume", f"{tmp}/first"), 0)
            self.assertEqual(len(Endpoint.payloads), 1)
            out = Path(tmp) / "second/admincalc-tw"
            result = json.loads((out / "result.json").read_bytes())
            self.assertTrue(result["complete"])
            self.assertEqual(result["denominator"]["observed"], 200)
            self.assertEqual(result["resumed_item_count"], 1)
            first = Path(tmp) / "first/admincalc-tw/logs"
            self.assertEqual(
                len(list((out / "logs").glob("*.eval"))), len(list(first.glob("*.eval")))
            )
            with (out / "items.csv").open() as fh:
                self.assertEqual(
                    sum(row["correct"] in ("0", "1") for row in csv.DictReader(fh)), 200
                )

    def test_provider_error_keeps_full_denominator(self) -> None:
        with TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            Endpoint.fail_once = True
            status = main(
                [
                    "eval",
                    "--model",
                    "one-error",
                    "--dataset",
                    "admincalc-tw",
                    "--target-vendor",
                    "other",
                    "--base-url",
                    f"http://127.0.0.1:{server.server_port}/v1",
                    "--output-dir",
                    tmp,
                ]
            )
            self.assertEqual(status, 1)
            out = Path(tmp) / "admincalc-tw"
            result = json.loads((out / "result.json").read_bytes())
            self.assertEqual(result["denominator"]["expected"], 200)
            self.assertEqual(result["denominator"]["observed"], 200)
            self.assertEqual(result["provider_error_count"], 1)
            self.assertEqual(result["incomplete_count"], 1)
            self.assertFalse(result["complete"])
            with (out / "items.csv").open() as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 200)
            self.assertEqual(sum(row["error"] == "provider_error" for row in rows), 1)
            self.assertEqual(sum(row["correct"] in ("0", "1") for row in rows), 199)

    def test_official_results(self) -> None:
        with TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            url = f"http://127.0.0.1:{server.server_port}/v1"
            panel = Path(tmp) / "panel.json"
            panel.write_text(
                json.dumps(
                    dict(
                        mode="custom_judges",
                        judges=[
                            dict(
                                model=name,
                                judge_id=name,
                                protocol="chat_completions",
                                base_url=url,
                                role="primary",
                            )
                            for name in ["judge1", "judge2", "judge3"]
                        ],
                    )
                )
            )
            Endpoint.reasoning.clear()
            datasets = ["context-tw", "admincalc-tw", "laborcalc-tw"]
            status = main(
                [
                    "eval",
                    "--dataset",
                    ",".join(datasets),
                    "--model",
                    "test",
                    "--target-vendor",
                    "other",
                    "--base-url",
                    url,
                    "--output-dir",
                    tmp,
                    "--panel-config",
                    str(panel),
                    "--geo-off-verified",
                    "--calc-thinking",
                    "max_openrouter",
                ]
            )
            self.assertEqual(status, 0)
            # Context target and judges run first. Only Calc requests ask for max effort.
            self.assertEqual(Endpoint.reasoning[: 285 * 4], [None] * (285 * 4))
            self.assertEqual(Endpoint.reasoning[285 * 4 :], [{"effort": "max"}] * 600)
            for dataset in datasets:
                out = Path(tmp) / dataset
                result = json.loads((out / "result.json").read_bytes())
                self.assertEqual(result["incomplete_count"], 0)
                if dataset == "context-tw":
                    self.assertEqual(result["judge_panel_status"], "custom_judges")
                    self.assertEqual(result["sampling"]["max_tokens"], 2048)
                    self.assertIsNotNone(result["ci_95"])
                    # Independently replay the exact answers and votes with the public scorer.
                    repo = Path(tmp) / "source"
                    repo.mkdir()
                    checkout(dataset, repo)
                    replay = Path(tmp) / "replay"
                    runner = importlib.import_module("context_tw.self_eval")
                    self.assertEqual(
                        runner.main(
                            [
                                "score",
                                "--dataset",
                                str(repo / "data/slots-v1.0-public-100.json"),
                                "--model",
                                "test",
                                "--target-vendor",
                                "other",
                                "--base-url",
                                url,
                                "--panel-config",
                                str(panel),
                                "--raw-predictions",
                                str(out / "raw_predictions.jsonl"),
                                "--verdicts",
                                str(out / "verdicts.jsonl"),
                                "--output-dir",
                                str(replay),
                            ]
                        ),
                        0,
                    )
                    official_result = json.loads((replay / "result.json").read_bytes())
                    for key in ("score", "ci_95", "denominator", "incomplete_count", "sampling"):
                        self.assertEqual(result[key], official_result[key])
                else:
                    self.assertEqual(result["sampling"]["thinking"], "max_openrouter")
                    targets = json.loads((out / "index.json").read_bytes())["targets"]
                    official = next(iter(targets.values()))["splits"]["public"]
                    self.assertEqual(result["score"], official["score"])
                    self.assertEqual(
                        result["denominator"]["expected"], 400 if dataset == "laborcalc-tw" else 200
                    )

            partial = Path(tmp) / "partial"
            self.assertEqual(
                main(
                    [
                        "eval",
                        "--dataset",
                        "admincalc-tw",
                        "--calc-limit",
                        "1",
                        "--model",
                        "test",
                        "--target-vendor",
                        "other",
                        "--base-url",
                        url,
                        "--output-dir",
                        str(partial),
                    ]
                ),
                1,
            )
            summary = json.loads((partial / "admincalc-tw/result.json").read_bytes())
            self.assertEqual(summary["sampling"]["thinking"], "default")
            self.assertEqual(Endpoint.reasoning[-2:], [None, None])
            self.assertIsNone(summary["score"])
            self.assertEqual(summary["incomplete_count"], 198)

            selected = Path(tmp) / "selected"
            ids = [
                "annual_leave_days/2026Q4/public/0022",
                "annual_leave_days/2026Q4/public/0081",
                "ban_checksum/admincalc-2026Q4/public/0001",
                "minguo_year/admincalc-2026Q4/public/0001",
            ]
            Endpoint.reasoning.clear()
            self.assertEqual(
                main(
                    [
                        "eval",
                        "--dataset",
                        "laborcalc-tw,admincalc-tw",
                        "--model",
                        "test",
                        "--target-vendor",
                        "other",
                        "--base-url",
                        url,
                        "--output-dir",
                        str(selected),
                        "--calc-sample-id",
                        ",".join(ids[:3]),
                        "--calc-sample-id",
                        ids[3],
                        "--calc-thinking",
                        "max_openrouter",
                    ]
                ),
                1,
            )
            self.assertEqual(Endpoint.reasoning, [{"effort": "max"}] * 4)
            for name, expected, total in [
                ("laborcalc-tw", ids[:2], 400),
                ("admincalc-tw", ids[2:], 200),
            ]:
                out = selected / name
                result = json.loads((out / "result.json").read_bytes())
                self.assertIsNone(result["score"])
                self.assertFalse(result["complete"])
                self.assertEqual(result["incomplete_count"], total - 2)
                self.assertEqual(result["denominator"]["observed"], 2)
                self.assertCountEqual(result["sampling"]["sample_ids"], expected)
                with (out / "items.csv").open() as fh:
                    rows = list(csv.DictReader(fh))
                    self.assertCountEqual([r["item_id"] for r in rows], expected)
                    self.assertTrue(all(r["error"] == "" for r in rows))
                    self.assertEqual(result["provider_error_count"], 0)
                    if name == "laborcalc-tw":
                        self.assertEqual([r["correct"] for r in rows], ["0", "0"])
