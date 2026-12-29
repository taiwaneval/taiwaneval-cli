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
from urllib.parse import urlsplit

CalcSelection = tuple[Path, dict[str, list[str]]]

CALC_RELEASES = {"laborcalc-tw": "2026Q4", "admincalc-tw": "admincalc-2026Q4"}
PINS = {
    "laborcalc-tw": "878718ba7ef95f34ba9a0c1488e97d54f5f89bb9",
    "admincalc-tw": "9031e750fbc850cba69622d74c70b6161c58e225",
    "context-tw": "40f61d78be33b7b8acae08e8479f100ef4784a22",
}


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


def calc(
    args: argparse.Namespace, dataset: str, out: Path, selection: CalcSelection | None = None
) -> None:
    importlib.import_module("inspect_ai")
    release = CALC_RELEASES[dataset]
    target = f"{args.model}@api@openai-compat@direct"
    env = dict(
        os.environ,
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
        manifests = sorted((root / "gold/releases" / release / "public").glob("*.manifest.json"))
        expected = {}
        for path in manifests:
            manifest = json.loads(path.read_bytes())
            family = manifest["family"]
            expected[family] = manifest["n"]
            if selected and family not in selected:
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
                "--temperature",
                "0",
                "-T",
                f"release={release}",
                "-T",
                "split=public",
                "-T",
                f"family={family}",
                "-T",
                f"evaluation_target={target}",
                "-T",
                "answer_mode=direct",
                "-T",
                f"thinking={args.calc_thinking}",
                "--log-dir",
                f"eval/logs/{release}",
                "--display",
                "none",
                "--timeout",
                "180",
                "--no-fail-on-error",
                "--max-retries",
                "1",
            ]
            if args.calc_max_tokens:
                cmd.extend(["--max-tokens", str(args.calc_max_tokens)])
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
            sampling=dict(
                temperature=0,
                answer_mode="direct",
                thinking=args.calc_thinking,
                max_tokens=args.calc_max_tokens,
                limit_per_family=args.calc_limit,
            ),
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
            result["sampling"]["sample_ids"] = [item for ids in selected.values() for item in ids]
        shutil.copytree(root / "eval/logs" / release, out / "logs")
        shutil.copy(index / "index.json", out / "index.json")
        result["provider_error_count"] = export_items(index, out, errors)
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
    p.add_argument("--calc-max-tokens", type=int)
    p.add_argument(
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
    if args.calc_max_tokens is not None and args.calc_max_tokens < 1:
        parser.error("--calc-max-tokens must be positive")
    if args.context_max_tokens is not None and args.context_max_tokens < 1:
        parser.error("--context-max-tokens must be positive")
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
