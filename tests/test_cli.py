import json
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from taiwaneval_cli import ensure_ca_certificates, main


class CliTest(unittest.TestCase):
    def test_isolation(self) -> None:
        with TemporaryDirectory() as tmp, patch("taiwaneval_cli.calc") as calc:

            def write(args: object, dataset: str, out: Path) -> None:
                (out / "result.json").write_text(json.dumps({"score": 0.5, "incomplete_count": 0}))

            calc.side_effect = write
            status = main(
                [
                    "eval",
                    "--dataset",
                    "context-tw,admincalc-tw",
                    "--model",
                    "test",
                    "--target-vendor",
                    "other",
                    "--base-url",
                    "http://localhost/v1",
                    "--output-dir",
                    tmp,
                ]
            )
            self.assertEqual(status, 1)
            calc.assert_called_once()

    def test_missing_judge_key_before_generation(self) -> None:
        import os
        from contextlib import redirect_stderr
        from importlib.util import find_spec
        from io import StringIO

        if not find_spec("context_tw"):
            self.skipTest("requires context extra")
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, clear=True),
            patch("taiwaneval_cli.checkout") as fetch,
            patch("taiwaneval_cli.calc") as calc,
        ):
            panel = Path(tmp) / "judges.json"
            panel.write_text(
                json.dumps(
                    {
                        "mode": "custom_judges",
                        "judges": [
                            {
                                "judge_id": name,
                                "model": name,
                                "role": "primary",
                                "protocol": "chat_completions",
                                "base_url": "http://localhost/v1",
                                "api_key_env": "MISSING_JUDGE",
                            }
                            for name in ("one", "two", "three")
                        ],
                    }
                )
            )
            calc.side_effect = lambda args, dataset, out: (out / "result.json").write_text(
                '{"score":0,"incomplete_count":0}'
            )
            err = StringIO()
            with redirect_stderr(err):
                status = main(
                    [
                        "eval",
                        "--dataset",
                        "context-tw,laborcalc-tw",
                        "--model",
                        "test",
                        "--target-vendor",
                        "other",
                        "--base-url",
                        "http://localhost/v1",
                        "--panel-config",
                        str(panel),
                        "--geo-off-verified",
                        "--output-dir",
                        tmp,
                    ]
                )
            self.assertEqual(status, 1)
            self.assertIn("missing judge variable MISSING_JUDGE", err.getvalue())
            fetch.assert_not_called()
            calc.assert_called_once()

    def test_context_inference_options(self) -> None:
        def fetch(dataset: str, root: Path) -> None:
            for name in ("baseline/public-100-scores-v1.1.json", "data/slots-v1.0-public-100.json"):
                (root / name).parent.mkdir()
                (root / name).write_text("{}")

        cases: list[tuple[list[str], str, int | None]] = [
            ([], "direct", None),
            (["--context-answer-mode", "max"], "max", None),
            (["--context-answer-mode", "cot", "--context-max-tokens", "16384"], "cot", 16384),
        ]
        for flags, mode, tokens in cases:
            with (
                self.subTest(flags=flags),
                TemporaryDirectory() as tmp,
                patch("taiwaneval_cli.checkout", side_effect=fetch),
                patch("taiwaneval_cli.ensure_ca_certificates"),
                # Last: patch() itself resolves names through import_module on Python 3.12.
                patch("taiwaneval_cli.importlib.import_module") as load,
            ):
                panel = Path(tmp) / "judges.json"
                panel.write_text("{}")
                runner: MagicMock = load.return_value
                runner.JudgePanelConfig.model_validate_json.return_value.judges = []
                runner.run_self_eval.side_effect = lambda **kwargs: (
                    kwargs["output_dir"] / "result.json"
                ).write_text('{"score":0,"incomplete_count":0}')
                status = main(
                    [
                        *("eval", "--dataset", "context-tw", "--model", "test"),
                        *("--target-vendor", "other", "--base-url", "http://localhost/v1"),
                        *("--panel-config", str(panel), "--geo-off-verified"),
                        *("--output-dir", tmp),
                        *flags,
                    ]
                )
                self.assertEqual(status, 0)
                config = runner.TargetEndpointConfig.call_args.kwargs
                self.assertEqual((config["answer_mode"], config["max_tokens"]), (mode, tokens))

    def calc_call(self, *flags: str) -> tuple[list[str], dict[str, str]]:
        """Return the Inspect command and environment that a Calc run would use."""

        def fetch(dataset: str, root: Path) -> None:
            folder = root / "gold/releases/2026Q4/public"
            folder.mkdir(parents=True)
            (folder / "demo.manifest.json").write_text('{"family":"demo","n":1}')

        with (
            TemporaryDirectory() as tmp,
            redirect_stderr(StringIO()),
            patch("taiwaneval_cli.checkout", side_effect=fetch),
            patch.dict("os.environ", {"INSPECT_EVAL_TEMPERATURE": "0.7"}),
            patch("taiwaneval_cli.subprocess.run") as run,
            patch("taiwaneval_cli.importlib.import_module"),
        ):
            run.side_effect = CalledProcessError(1, ["python", "-m"])
            args = ["eval", "--dataset", "laborcalc-tw", "--model", "m", "--target-vendor", "other"]
            if "--base-url" not in flags:
                args += ["--base-url", "http://localhost/v1"]
            self.assertEqual(main([*args, "--output-dir", tmp, *flags]), 1)
            run.assert_called_once()
            return run.call_args.args[0], run.call_args.kwargs["env"]

    def test_calc_default_command_is_unchanged(self) -> None:
        cmd, env = self.calc_call()
        solver = cmd[cmd.index("--solver") + 1]
        expected = (
            "-m inspect_ai eval eval/tasks/rules_registry.py@rules_registry "
            f"--solver {solver} --model openai-api/myapi/m --temperature 0 "
            "-T release=2026Q4 -T split=public -T family=demo "
            "-T evaluation_target=m@api@openai-compat@direct -T answer_mode=direct "
            "-T thinking=default --log-dir eval/logs/2026Q4 --display none --timeout 180 "
            "--no-fail-on-error --max-retries 1"
        )
        self.assertEqual(cmd[1:], expected.split(" "))
        self.assertEqual(env["INSPECT_EVAL_TEMPERATURE"], "0.7")

    def test_calc_official_max_command(self) -> None:
        cases = {
            "max_openrouter": ("max_openrouter", None),
            "high_openrouter_mxfp4": ("high_openrouter_mxfp4", None),
            "enable_dashscope": ("enable_dashscope", None),
            "enable": ("enable", None),
            "effort_max": ("default", "max"),
            "effort_xhigh": ("default", "xhigh"),
            "effort_high": ("default", "high"),
        }
        for mode, (thinking, effort) in cases.items():
            with self.subTest(mode=mode):
                cmd, env = self.calc_call("--calc-official-max", mode)
                self.assertNotIn("--temperature", cmd)
                self.assertNotIn("INSPECT_EVAL_TEMPERATURE", env)
                self.assertIn(f"thinking={thinking}", cmd)
                self.assertIn("evaluation_target=m@api@openai-compat@max", cmd)
                self.assertEqual(cmd[cmd.index("--max-tokens") + 1], "65536")
                self.assertEqual(cmd[cmd.index("--timeout") + 1], "1800")
                self.assertIn("client_timeout=1800", cmd)
                self.assertEqual("--reasoning-effort" in cmd, effort is not None)
                if effort:
                    self.assertEqual(cmd[cmd.index("--reasoning-effort") + 1], effort)

    def test_calc_official_cot_command(self) -> None:
        cmd, env = self.calc_call("--calc-official-cot")
        self.assertNotIn("INSPECT_EVAL_TEMPERATURE", env)
        self.assertEqual(cmd[cmd.index("--temperature") + 1], "0")
        self.assertEqual(cmd[cmd.index("--max-tokens") + 1], "4096")
        self.assertEqual(cmd[cmd.index("--timeout") + 1], "1800")
        self.assertIn("answer_mode=cot", cmd)
        self.assertIn("thinking=default", cmd)
        self.assertIn("evaluation_target=m@api@openai-compat@cot", cmd)

    def test_calc_official_max_overrides(self) -> None:
        cmd, _ = self.calc_call(
            *("--calc-official-max", "enable", "--calc-max-tokens", "32768"),
            *("--calc-timeout", "7200", "--calc-max-connections", "4"),
        )
        self.assertEqual(cmd[cmd.index("--max-tokens") + 1], "32768")
        self.assertEqual(cmd[cmd.index("--timeout") + 1], "7200")
        self.assertIn("client_timeout=7200", cmd)
        self.assertEqual(cmd[cmd.index("--max-connections") + 1], "4")

    def test_opencode_session_header(self) -> None:
        for url, present in (
            ("https://opencode.ai/zen/v1", True),
            ("https://notopencode.ai/v1", False),
        ):
            cmd, _ = self.calc_call("--calc-official-max", "effort_max", "--base-url", url)
            self.assertEqual(any("x-opencode-session" in part for part in cmd), present)

    def test_invalid_inference_options(self) -> None:
        for flags in (
            ["--calc-thinking", "unsupported"],
            ["--calc-official-max", "disable"],
            ["--calc-official-max", "default"],
            ["--calc-official-max", "effort_max", "--calc-thinking", "disable"],
            ["--calc-official-max", "effort_max", "--calc-official-cot"],
            ["--calc-resume", "runs", "--calc-limit", "1"],
            ["--calc-timeout", "0"],
            ["--calc-max-connections", "0"],
            ["--context-max-tokens", "0"],
            ["--context-answer-mode", "fast"],
        ):
            with (
                self.subTest(flags=flags),
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit) as stop,
            ):
                main(
                    [
                        *("eval", "--dataset", "context-tw", "--model", "test"),
                        *("--target-vendor", "other", "--base-url", "http://localhost/v1"),
                        *flags,
                    ]
                )
            self.assertEqual(stop.exception.code, 2)
            self.assertNotIn("unrecognized arguments", err.getvalue())

    def test_calc_selection_validates_all_datasets_before_inference(self) -> None:
        def fetch(dataset: str, root: Path) -> None:
            release = "2026Q4" if dataset == "laborcalc-tw" else "admincalc-2026Q4"
            folder = root / "gold/releases" / release / "public"
            folder.mkdir(parents=True)
            (folder / "demo.manifest.json").write_text('{"family":"demo","n":1}')
            (folder / "demo.jsonl").write_text(
                json.dumps({"item_id": f"demo/{release}/public/0001"})
            )

        item = "demo/2026Q4/public/0001"
        other = "demo/admincalc-2026Q4/public/0001"
        for ids, extra in [
            (item, []),
            (item + "," + other + ",", []),
            (item + "," + other, ["--calc-sample-id", item]),
            (item + "," + other, ["--dataset", "laborcalc-tw,admincalc-tw,context-tw"]),
            (item + "," + other + "9", []),
            (item + "," + item + "," + other, []),
            ("0001", []),
            ("", []),
            (item + "," + other, ["--calc-limit", "1"]),
        ]:
            with (
                self.subTest(ids=ids, extra=extra),
                patch("taiwaneval_cli.checkout", side_effect=fetch),
                patch("taiwaneval_cli.calc") as calc,
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit) as stop,
            ):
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
                        "http://localhost/v1",
                        "--calc-sample-id",
                        ids,
                        *extra,
                    ]
                )
            self.assertEqual(stop.exception.code, 2)
            self.assertNotIn("unrecognized arguments", err.getvalue())
            calc.assert_not_called()

    def test_ca_certificate_fallback(self) -> None:
        import os

        for env, native, expected in (
            ({}, [], "/certifi.pem"),
            ({}, [{"subject": "root"}], None),
            ({"SSL_CERT_FILE": "/mine.pem"}, [], "/mine.pem"),
        ):
            with (
                self.subTest(env=env, native=native),
                patch.dict(os.environ, env, clear=True),
                patch("taiwaneval_cli.ssl.create_default_context") as tls,
                patch("taiwaneval_cli.importlib.import_module") as load,
            ):
                tls.return_value.get_ca_certs.return_value = native
                load.return_value.where.return_value = "/certifi.pem"
                ensure_ca_certificates()
                self.assertEqual(os.environ.get("SSL_CERT_FILE"), expected)
