"""Dispatch public TaiwanEval self-evaluations."""

import argparse
import csv
import hashlib
import importlib
import json
import os
import shutil
import ssl
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

CalcSelection = tuple[Path, dict[str, list[str]]]

CALC_RELEASES = {"laborcalc-tw": "2026Q4", "admincalc-tw": "admincalc-2026Q4"}
PINS = {
    "laborcalc-tw": "878718ba7ef95f34ba9a0c1488e97d54f5f89bb9",
    "admincalc-tw": "9031e750fbc850cba69622d74c70b6161c58e225",
    "context-tw": "40f61d78be33b7b8acae08e8479f100ef4784a22",
}
# How each endpoint type is asked for its highest reasoning: the task's thinking
# preset, plus the top-level reasoning_effort where the endpoint takes that instead.
OFFICIAL_MAX: dict[str, tuple[str, str | None]] = {
    "effort_max": ("default", "max"),
    "effort_xhigh": ("default", "xhigh"),
    "effort_high": ("default", "high"),
    "max_openrouter": ("max_openrouter", None),
    "high_openrouter_mxfp4": ("high_openrouter_mxfp4", None),
    "enable_dashscope": ("enable_dashscope", None),
    "enable": ("enable", None),
}
OFFICIAL_MAX_TOKENS = 65536
OFFICIAL_COT_TOKENS = 4096
OFFICIAL_TIMEOUT = 1800


class SetupError(Exception):
    pass


def checkout(dataset: str, root: Path) -> None:
    for args in (
        ["init", "-q"],
        ["fetch", "-q", "--depth=1", f"https://github.com/taiwaneval/{dataset}.git", PINS[dataset]],
        ["checkout", "-q", "--detach", PINS[dataset]],
    ):
        subprocess.run(["git", *args], cwd=root, check=True)


def ensure_ca_certificates() -> None:
    """Fall back to certifi when Python has no CA certificates (python.org macOS builds)."""
    if "SSL_CERT_FILE" in os.environ or ssl.create_default_context().get_ca_certs():
        return
    os.environ["SSL_CERT_FILE"] = importlib.import_module("certifi").where()


def context(args: argparse.Namespace, out: Path) -> None:
    if not args.panel_config:
        raise SetupError("provide --panel-config with three judges")
    runner = importlib.import_module("context_tw.self_eval")
    panel = runner.JudgePanelConfig.model_validate_json(args.panel_config.read_bytes())
    panel.validate_for_target(args.model, args.target_vendor)
    for judge in panel.judges:
        if judge.api_key_env and not os.getenv(judge.api_key_env, "").strip():
            raise SetupError(f"missing judge variable {judge.api_key_env}")
    if not args.geo_off_verified:
        raise SetupError("verify hidden geolocation is disabled before using --geo-off-verified")
    ensure_ca_certificates()
    if panel.mode == "custom_judges":
        print(
            "custom_judges: scores cannot be compared directly to official scores", file=sys.stderr
        )
    target = runner.TargetEndpointConfig(
        model=args.model,
        base_url=args.base_url,
        target_vendor=args.target_vendor,
        api_key_env=args.api_key_env,
        answer_mode=args.context_answer_mode,
        max_tokens=args.context_max_tokens,
        hidden_geo_disabled_and_verified=True,
    )
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        checkout("context-tw", root)
        baseline = (root / "baseline/public-100-scores-v1.1.json").read_bytes()
        runner.run_self_eval(
            dataset=runner.ContextDataset.model_validate_json(
                (root / "data/slots-v1.0-public-100.json").read_bytes()
            ),
            target_config=target,
            panel_config=panel,
            output_dir=out,
            baseline=runner.PublicBaselineTable.model_validate_json(baseline),
            baseline_sha256=hashlib.sha256(baseline).hexdigest(),
        )


def select_samples(root: Path, release: str, requested: set[str]) -> dict[str, list[str]]:
    folder = root / "gold/releases" / release / "public"
    selected = {}
    for path in sorted(folder.glob("*.manifest.json")):
        family = json.loads(path.read_bytes())["family"]
        with (folder / f"{family}.jsonl").open(encoding="utf-8") as rows:
            ids = [json.loads(row)["item_id"] for row in rows]
        matches = [item for item in ids if item in requested]
        if matches:
            selected[family] = matches
    return selected


def export_items(index: Path, out: Path, errors: int) -> int:
    failures = {}
    if errors:
        read_samples = importlib.import_module("inspect_ai.log").read_eval_log_sample_summaries
        for log in (out / "logs").glob("*.eval"):
            for sample in read_samples(log):
                if sample.error:
                    failures[sample.id] = (
                        "provider_error"
                        if "calc_provider_error" in sample.error
                        else "sample_error"
                    )
    with (
        (index / "items.csv").open(newline="") as source,
        (out / "items.csv").open("w", newline="") as dest,
    ):
        reader = csv.DictReader(source)
        writer = csv.DictWriter(dest, fieldnames=[*(reader.fieldnames or []), "error"])
        writer.writeheader()
        for row in reader:
            if row["item_id"] in failures:
                row.update(correct="", error=failures[row["item_id"]])
            writer.writerow(row)
    return sum(kind == "provider_error" for kind in failures.values())


def check_answers(dataset: str, out: Path, secret: str, expect_reasoning: bool) -> int:
    """Count answers that show reasoning, and report why an official-settings run fell short."""
    read_samples = importlib.import_module("inspect_ai.log").read_eval_log_samples
    answered = reasoned = 0
    errors = []
    for log in sorted((out / "logs").glob("*.eval")):
        for sample in read_samples(log, all_samples_required=False):
            if sample.error:
                # The sample error starts with the whole request, so prefer the endpoint's reply.
                replies = [e.error for e in sample.events if e.event == "model" and e.error]
                errors.append(replies[-1] if replies else sample.error.message)
                continue
            answered += 1
            usage = sample.output.usage
            blocks = [
                block
                for message in sample.messages
                if message.role == "assistant" and isinstance(message.content, list)
                for block in message.content
            ]
            if (usage and usage.reasoning_tokens) or any(b.type == "reasoning" for b in blocks):
                reasoned += 1
    if errors:
        first = " ".join(errors[0].replace(secret, "[key]").split())[:400]
        print(dataset, f"{len(errors)} items failed, first error: {first}", file=sys.stderr)
    if expect_reasoning and answered and not reasoned:
        print(
            dataset,
            "no reasoning seen in any answer: the endpoint may have ignored the setting,"
            " or may not report reasoning",
            file=sys.stderr,
        )
    return reasoned


def resume_logs(previous: Path, result: dict[str, Any], logs: Path) -> list[Path]:
    """Copy the clean logs of an earlier identical run and return the ones with failed items."""
    try:
        before = json.loads((previous / "result.json").read_bytes())
    except OSError:
        raise SetupError(f"no result.json in {previous}") from None
    for key in ("dataset", "revision", "target_model", "base_url", "sampling"):
        if before.get(key) != result[key]:
            raise SetupError(f"--calc-resume needs the same settings, but {key} differs")
    read_samples = importlib.import_module("inspect_ai.log").read_eval_log_sample_summaries
    logs.mkdir(parents=True, exist_ok=True)
    failed = []
    for log in sorted((previous / "logs").glob("*.eval")):
        if any(sample.error for sample in read_samples(log)):
            failed.append(log.resolve())
        else:
            shutil.copy(log, logs)
    if not failed:
        raise SetupError(f"no failed items to rerun in {previous}")
    return failed


def calc(
    args: argparse.Namespace, dataset: str, out: Path, selection: CalcSelection | None = None
) -> None:
    importlib.import_module("inspect_ai")
    release = CALC_RELEASES[dataset]
    official_max = args.calc_official_max
    official = bool(official_max or args.calc_official_cot)
    answer_mode = "cot" if args.calc_official_cot else "direct"
    target = f"{args.model}@api@openai-compat@{'max' if official_max else answer_mode}"
    thinking, effort = OFFICIAL_MAX[official_max] if official_max else (args.calc_thinking, None)
    temperature = None if official_max else 0
    max_tokens = args.calc_max_tokens or (
        OFFICIAL_MAX_TOKENS
        if official_max
        else OFFICIAL_COT_TOKENS
        if args.calc_official_cot
        else None
    )
    timeout = args.calc_timeout or (OFFICIAL_TIMEOUT if official else 180)
    sampling: dict[str, Any] = dict(
        temperature=temperature,
        answer_mode=answer_mode,
        thinking=thinking,
        max_tokens=max_tokens,
        limit_per_family=args.calc_limit,
    )
    if official:
        sampling.update(official_max=official_max, reasoning_effort=effort, timeout=timeout)
    settings: dict[str, Any] = dict(
        dataset=dataset,
        revision=PINS[dataset],
        target_model=args.model,
        base_url=args.base_url,
        sampling=sampling,
    )
    env = dict(
        # Inspect also reads options such as temperature from INSPECT_EVAL_* variables.
        {k: v for k, v in os.environ.items() if not (official and k.startswith("INSPECT_EVAL_"))},
        MYAPI_BASE_URL=args.base_url,
        MYAPI_API_KEY=os.environ[args.api_key_env] if args.api_key_env else "unused",
    )
    with ExitStack() as stack:
        if selection is not None:
            root, selected = selection
        else:
            root = Path(stack.enter_context(TemporaryDirectory()))
            checkout(dataset, root)
            selected = {}
        log_dir = root / "eval/logs" / release
        retry = []
        if args.calc_resume:
            retry = resume_logs(args.calc_resume / dataset, settings, log_dir)
        for log in retry:
            # Inspect keeps the answered items and repeats only the failed ones.
            subprocess.run(
                [
                    *(sys.executable, "-m", "inspect_ai", "eval-retry", str(log)),
                    *("--log-dir", f"eval/logs/{release}", "--display", "none"),
                    "--no-fail-on-error",
                ],
                cwd=root,
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        manifests = sorted((root / "gold/releases" / release / "public").glob("*.manifest.json"))
        expected = {}
        for path in manifests:
            manifest = json.loads(path.read_bytes())
            family = manifest["family"]
            expected[family] = manifest["n"]
            if args.calc_resume or (selected and family not in selected):
                continue
            cmd = [
                sys.executable,
                "-m",
                "inspect_ai",
                "eval",
                "eval/tasks/rules_registry.py@rules_registry",
                "--solver",
                f"{Path(__file__).with_name('calc_solver.py')}@checked_generate",
                "--model",
                f"openai-api/myapi/{args.model}",
                *([] if temperature is None else ["--temperature", str(temperature)]),
                "-T",
                f"release={release}",
                "-T",
                "split=public",
                "-T",
                f"family={family}",
                "-T",
                f"evaluation_target={target}",
                "-T",
                f"answer_mode={answer_mode}",
                "-T",
                f"thinking={thinking}",
                "--log-dir",
                f"eval/logs/{release}",
                "--display",
                "none",
                "--timeout",
                str(timeout),
                "--no-fail-on-error",
                "--max-retries",
                "5" if official else "1",
            ]
            if official:
                cmd.extend(["--retry-on-error", "1"])
                # OpenCode rejects requests that carry no session ID.
                if urlsplit(args.base_url).hostname == "opencode.ai":
                    headers = json.dumps({"x-opencode-session": str(uuid4())})
                    cmd.extend(["-M", f"default_headers={headers}"])
            if official or args.calc_timeout:
                # Otherwise the HTTP client gives up after its own 10 minutes.
                cmd.extend(["-M", f"client_timeout={timeout}"])
            if effort:
                cmd.extend(["--reasoning-effort", effort])
            if args.calc_max_connections:
                cmd.extend(["--max-connections", str(args.calc_max_connections)])
            if max_tokens:
                cmd.extend(["--max-tokens", str(max_tokens)])
            if selected:
                cmd.extend(["--sample-id", ",".join(selected[family])])
            if args.calc_limit:
                cmd.extend(["--limit", str(args.calc_limit)])
            subprocess.run(
                cmd,
                cwd=root,
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        subprocess.run(
            [sys.executable, "eval/aggregate.py", "--release", release, "--source", "logs"],
            cwd=root,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        index = root / "index" / release
        public = json.loads((index / "index.json").read_bytes())["targets"][target]["splits"][
            "public"
        ]
        families = public["families"]
        missing = sum(n - families.get(f, {}).get("n", 0) for f, n in expected.items())
        errors = sum(v["n_error"] for v in families.values())
        result = dict(
            schema_version="1.0",
            dataset=dataset,
            dataset_version=release,
            revision=PINS[dataset],
            split="public",
            target_model=args.model,
            target_vendor=args.target_vendor,
            endpoint_type="openai_chat_completions",
            base_url=args.base_url,
            sampling=sampling,
            score=public["score"],
            ci_95=None,
            denominator=dict(
                expected=sum(expected.values()),
                observed=sum(expected.values()) - missing,
                scored=sum(v["n_scored"] for v in families.values()),
                control=public["n_control"],
            ),
            incomplete_count=missing + errors,
            judge_panel_status="not_applicable",
            baseline_ref=None,
            complete=public["status"] == "ok" and not errors,
            family_scores=public["family_scores"],
        )
        if selected:
            sampling["sample_ids"] = [item for ids in selected.values() for item in ids]
        if args.calc_resume:
            result["resumed_item_count"] = json.loads(
                (args.calc_resume / dataset / "result.json").read_bytes()
            )["incomplete_count"]
        shutil.copytree(root / "eval/logs" / release, out / "logs")
        shutil.copy(index / "index.json", out / "index.json")
        result["provider_error_count"] = export_items(index, out, errors)
        if official:
            reasoned = check_answers(dataset, out, env["MYAPI_API_KEY"], bool(official_max))
            if official_max:
                result["reasoning_observed_count"] = reasoned
        (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="taiwaneval")
    p = parser.add_subparsers(required=True).add_parser("eval")
    for flag in ("model", "target-vendor", "base-url", "dataset"):
        p.add_argument("--" + flag, required=True)
    p.add_argument("--api-key-env")
    p.add_argument("--panel-config", type=Path)
    p.add_argument("--geo-off-verified", action="store_true")
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--calc-limit", type=int)
    subset.add_argument(
        "--calc-sample-id",
        action="append",
        metavar="ID[,ID...]",
        help="full public item IDs, repeatable (Calc datasets only, at least one per dataset)",
    )
    subset.add_argument(
        "--calc-resume",
        type=Path,
        metavar="DIR",
        help="rerun only the failed items of an earlier --output-dir, with the same settings",
    )
    p.add_argument("--calc-max-tokens", type=int)
    p.add_argument(
        "--calc-timeout",
        type=int,
        help="seconds allowed per Calc request (default: 180, or 1800 with an official setting)",
    )
    p.add_argument(
        "--calc-max-connections", type=int, help="concurrent Calc requests (default: Inspect's 10)"
    )
    reasoning = p.add_mutually_exclusive_group()
    reasoning.add_argument(
        "--calc-official-max",
        choices=tuple(OFFICIAL_MAX),
        metavar="MODE",
        help="run Calc with the website's @max settings: highest reasoning, no temperature, "
        "65536 output tokens. MODE is how your endpoint is asked to reason: "
        + ", ".join(OFFICIAL_MAX),
    )
    reasoning.add_argument(
        "--calc-official-cot",
        action="store_true",
        help="run Calc with the website's @cot settings, for models that cannot reason on their "
        "own: the prompt asks for the working, temperature 0, 4096 output tokens",
    )
    reasoning.add_argument(
        "--calc-thinking",
        # Shared THINKING_MODES in both pinned Calc rules_registry tasks.
        choices=(
            "default",
            "enable",
            "disable",
            "enable_dashscope",
            "disable_dashscope",
            "max_openrouter",
            "disable_openrouter",
            "high_openrouter_mxfp4",
        ),
        default="default",
        help="thinking preset for both Calc datasets (default: leave endpoint settings unchanged)",
    )
    p.add_argument(
        "--context-answer-mode",
        choices=("direct", "max", "cot"),
        default="direct",
        help="how the target answers Context-TW (default: direct); sets the default token budget",
    )
    p.add_argument(
        "--context-max-tokens",
        type=int,
        help="Context-TW output budget, reasoning included (default: 2048 direct, 8192 max/cot)",
    )
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    datasets = args.dataset.split(",")
    if not set(datasets) <= PINS.keys() or len(set(datasets)) != len(datasets):
        parser.error("choose distinct comma-separated datasets from " + ", ".join(PINS))
    url = urlsplit(args.base_url)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
    ):
        parser.error("use an HTTP(S) base URL without credentials, query or fragment")
    if args.api_key_env and not os.getenv(args.api_key_env, "").strip():
        parser.error("missing target API key environment variable")
    if args.calc_limit is not None and args.calc_limit < 1:
        parser.error("--calc-limit must be positive")
    for name in ("max_tokens", "timeout", "max_connections"):
        value = getattr(args, f"calc_{name}")
        if value is not None and value < 1:
            parser.error(f"--calc-{name.replace('_', '-')} must be positive")
    if args.context_max_tokens is not None and args.context_max_tokens < 1:
        parser.error("--context-max-tokens must be positive")
    if args.calc_resume and "context-tw" in datasets:
        parser.error("--calc-resume requires Calc datasets only")
    if not args.calc_sample_id:
        return evaluate(args, datasets)
    if "context-tw" in datasets:
        parser.error("--calc-sample-id requires Calc datasets only")
    ids = [item.strip() for group in args.calc_sample_id for item in group.split(",")]
    if "" in ids or len(set(ids)) != len(ids):
        parser.error("provide distinct, nonempty --calc-sample-id values")
    remaining = set(ids)
    selections: dict[str, CalcSelection] = {}
    with TemporaryDirectory() as tmp:
        for dataset in datasets:
            root = Path(tmp) / dataset
            try:
                root.mkdir()
                checkout(dataset, root)
                selected = select_samples(root, CALC_RELEASES[dataset], remaining)
            except (OSError, subprocess.CalledProcessError, ValueError, KeyError):
                print(dataset, "could not load public sample IDs", file=sys.stderr)
                return 1
            if not selected:
                parser.error(f"provide at least one full public item ID for {dataset}")
            selections[dataset] = (root, selected)
            for matches in selected.values():
                remaining.difference_update(matches)
        if remaining:
            parser.error("unknown public item IDs: " + ", ".join(sorted(remaining)))
        return evaluate(args, datasets, selections)


def evaluate(
    args: argparse.Namespace,
    datasets: list[str],
    selections: dict[str, CalcSelection] | None = None,
) -> int:
    failed = False
    for dataset in datasets:
        out = args.output_dir / dataset
        try:
            out.mkdir(parents=True, exist_ok=False)
            if dataset == "context-tw":
                context(args, out)
            elif selections is not None:
                calc(args, dataset, out, selections[dataset])
            else:
                calc(args, dataset, out)
            result = json.loads((out / "result.json").read_bytes())
            print(dataset, result["score"], out / "result.json")
            if result["incomplete_count"] or result["score"] is None:
                failed = True
            continue
        except SetupError as exc:
            message = str(exc)
        except FileExistsError:
            message = "output exists, choose a new --output-dir"
        except ImportError:
            extra = "context" if dataset == "context-tw" else "calc"
            message = f"install taiwaneval-cli[{extra}]"
        except subprocess.CalledProcessError as exc:
            stage = "Inspect eval" if exc.cmd[1] == "-m" else exc.cmd[1]
            message = f"{stage} failed ({exc.returncode})"
        except Exception as exc:
            message = f"{type(exc).__name__}: check endpoint, vendor, panel configuration and files"
        print(dataset, message, file=sys.stderr)
        failed = True
    return int(failed)
