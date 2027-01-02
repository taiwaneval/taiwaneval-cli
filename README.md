# TaiwanEval CLI

[![PyPI](https://img.shields.io/pypi/v/taiwaneval-cli)](https://pypi.org/project/taiwaneval-cli/)
[![Python versions](https://img.shields.io/badge/python-3.11%2B-blue)](https://pypi.org/project/taiwaneval-cli/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/taiwaneval/taiwaneval-cli/blob/main/LICENSE)

Run one or more public TaiwanEval datasets against an OpenAI-compatible chat
endpoint. The CLI downloads the pinned datasets and writes a separate
`result.json` for each one.

| Dataset | What it tests | Scoring |
| --- | --- | --- |
| [LaborCalc-TW](https://github.com/taiwaneval/laborcalc-tw) | Overtime pay and annual leave under Taiwan's labor laws | Exact integer match |
| [AdminCalc-TW](https://github.com/taiwaneval/admincalc-tw) | Business ID checksums and Minguo year conversions | Exact integer match |
| [Context-TW](https://github.com/taiwaneval/context-tw) | Whether answers reflect Taiwan's local context | Three configured judges |

## Install from PyPI

Use Python 3.11 or newer (tested on 3.12) in a fresh virtual environment.
Evaluations need Git and network access to GitHub.

```sh
python -m pip install 'taiwaneval-cli[all]'
taiwaneval eval --help
```

For just the two calculation datasets, install `taiwaneval-cli[calc]`.
For Context-TW alone, install `taiwaneval-cli[context]` to skip Inspect AI.
The base package without extras only provides argument parsing and help.

## Quick start

Try one LaborCalc-TW item with a local server that requires no authentication.
Set the model ID, base URL and vendor for your server. Use `other` for an
unlisted vendor.
This sends a real request to the target. No judge setup is needed.

```sh
taiwaneval eval --model my-model --target-vendor other \
  --base-url http://127.0.0.1:8000/v1 --dataset laborcalc-tw \
  --calc-sample-id annual_leave_days/2026Q4/public/0022 \
  --output-dir runs/quick-start
```

Check `runs/quick-start/laborcalc-tw/items.csv` for the answer and any error.
A successful one-item check still exits with status `1` because the dataset
is incomplete. For a full score, omit `--calc-sample-id` and choose a new
output directory.

## Evaluate

Set TARGET_API_KEY in your environment if authentication is required.
Omit `--api-key-env TARGET_API_KEY` for a local server without authentication.
Supply the base URL up to, but excluding, `/chat/completions`. Use the exact
served model ID and its base vendor. Use `other` for an unlisted vendor.

```sh
taiwaneval eval --model my-model --target-vendor other \
  --base-url http://127.0.0.1:8000/v1 --api-key-env TARGET_API_KEY \
  --dataset laborcalc-tw,admincalc-tw --output-dir runs/first
```

Select a single dataset by name or join distinct names with commas.
For a connectivity check add `--calc-limit 1` to run one item per Calc family.
A partial Calc run has no headline score and returns status 1. Choose a fresh
output directory for each run.

### Rerun specific Calc items

Copy full `item_id` values from `items.csv`. A number such as `0022` can occur
in multiple families. Repeat `--calc-sample-id` or separate IDs with commas.

```sh
taiwaneval eval --model my-model --target-vendor other \
  --base-url http://127.0.0.1:8000/v1 --api-key-env TARGET_API_KEY \
  --dataset laborcalc-tw,admincalc-tw --output-dir runs/recheck \
  --calc-sample-id annual_leave_days/2026Q4/public/0022,overtime_pay/2026Q4/public/0059 \
  --calc-sample-id minguo_year/admincalc-2026Q4/public/0001
```

Supply at least one ID per selected dataset. The CLI checks all IDs against
the pinned public splits before calling the model. Unknown, empty and duplicate
IDs are rejected. Omit `--calc-limit` and run Context-TW separately.
Only selected items run. Each dataset's `result.json` records its own IDs in
`sampling.sample_ids`. Partial runs retain the full denominator and return
status 1. Check `items.csv` for individual results.

### Rerun only the failed items

When some items failed, for example because the connection dropped, repeat the
same command with a new `--output-dir` and point `--calc-resume` at the earlier one:

```sh
taiwaneval eval --model my-model --target-vendor other \
  --base-url http://127.0.0.1:8000/v1 --api-key-env TARGET_API_KEY \
  --dataset laborcalc-tw,admincalc-tw --output-dir runs/second \
  --calc-resume runs/first
```

Answered items are kept, wrong answers included. The new folder holds the
complete result. The settings must match the earlier run. A selected dataset
without failed items is reported as an error, so list only those that need it.

### Match the website's settings

The reasoning models on the website are labelled `@max`: highest reasoning, no
temperature in the request, and enough room to finish. Add `--calc-official-max`
with the mode your endpoint understands:

| Mode | Endpoint | Sent in the request |
| --- | --- | --- |
| `effort_max` | Takes `reasoning_effort` and accepts `max` (e.g. OpenCode) | `reasoning_effort: max` |
| `effort_xhigh`, `effort_high` | Takes `reasoning_effort`, but this is the model's highest level | `reasoning_effort: xhigh` or `high` |
| `max_openrouter` | OpenRouter | `reasoning.effort: max` |
| `high_openrouter_mxfp4` | OpenRouter, GPT-OSS only | `reasoning.effort: high`, FP4 providers only |
| `enable_dashscope` | DashScope compatible mode | `enable_thinking: true` |
| `enable` | Chat templates with `enable_thinking` (e.g. vLLM, oMLX) | `chat_template_kwargs.enable_thinking: true` |

```sh
taiwaneval eval --model my-model --target-vendor other \
  --base-url https://openrouter.ai/api/v1 --api-key-env TARGET_API_KEY \
  --dataset laborcalc-tw,admincalc-tw --output-dir runs/max \
  --calc-official-max max_openrouter
```

The option allows 65,536 output tokens and 1,800 seconds per request. For a slow
local model, raise the time and lower the load, for example
`--calc-timeout 7200 --calc-max-connections 4`. Some website runs on local or
rented GPUs used `--calc-max-tokens 32768`. The CLI ignores `INSPECT_EVAL_*`
environment variables in this mode so they cannot change the settings.

The CLI never falls back to a weaker setting. If the endpoint rejects the
request, the items fail and the endpoint's message is printed. An endpoint can
also ignore the setting without saying so. `reasoning_observed_count` in
`result.json` counts the answers that showed reasoning, and the CLI warns when
there are none.

Models that cannot reason on their own are labelled `@cot` on the website. Use
`--calc-official-cot` for them. The prompt then asks for the working before the
answer, with temperature 0 and 4,096 output tokens.

Only full runs with one of these two options are comparable with the website.
Without them, the CLI sends temperature 0, keeps the direct prompt and labels
the run `@direct`.

### Calc thinking settings

`--calc-thinking` applies to both Calc datasets and leaves Context-TW unchanged.
The default (`default`) sends no thinking override. Choose a preset supported
by your endpoint. The CLI records the requested preset in `sampling.thinking`
in each Calc `result.json`. The endpoint may ignore or reject unsupported settings.

| Endpoint | Presets |
| --- | --- |
| Chat templates supporting `enable_thinking` (e.g. vLLM) | `enable`, `disable` |
| DashScope compatible mode | `enable_dashscope`, `disable_dashscope` |
| OpenRouter | `max_openrouter`, `disable_openrouter` |
| OpenRouter GPT-OSS with FP4 routing and no fallback | `high_openrouter_mxfp4` |

These presets keep temperature 0. To compare with the website, use
`--calc-official-max` instead. The two options cannot be combined.
`--calc-max-tokens` limits generation independently of the thinking preset.
The prompt still asks for a direct integer answer.

### Include Context-TW

Copy the [public panel example](https://github.com/taiwaneval/context-tw/blob/40f61d78be33b7b8acae08e8479f100ef4784a22/examples/judges.example.json)
to judges.json. Set each judge's base_url and api_key_env and export the
named variables. Keep secrets out of URLs, files and command arguments.
Official reasoning judges use chat_completions. Decision judges require
systemone_decisions. Follow the [vendor substitution rules](https://github.com/taiwaneval/context-tw/tree/40f61d78be33b7b8acae08e8479f100ef4784a22#vendor-substitution---target-vendor)
when a judge shares the target vendor. For three alternative chat judges
use mode `custom_judges` and three distinct judge IDs. **Custom panel scores
cannot be compared directly with official Context-TW scores.**

Verify that hidden geolocation is disabled before passing the flag below.
The public prompts go to your target and Context answers go to the configured
judges. Check permissions, retention and cost before running. A full Context
run uses 285 items and three votes per successful response, plus possible retries.

Pick the Context mode that matches your model. The budget counts reasoning
tokens too, so a reasoning model in `direct` mode can run out before it answers.

| Flag | Use for | Default budget |
|---|---|---:|
| `--context-answer-mode direct` (default) | Models that answer without reasoning | 2,048 |
| `--context-answer-mode max` | Reasoning models | 8,192 |
| `--context-answer-mode cot` | Models that write out their reasoning | 8,192 |

The released Context-TW 1.1 results use these same budgets. The mode is recorded
in `sampling` and sets the budget. It does not turn reasoning on at your endpoint
or change the prompt. Override the budget with `--context-max-tokens N`. Answers cut off
by the budget have `finish_reason` `length` in `raw_predictions.jsonl`, and an
empty answer scores as wrong. These options leave Calc unchanged.

```sh
taiwaneval eval --model my-model --target-vendor other \
  --base-url http://127.0.0.1:8000/v1 --api-key-env TARGET_API_KEY \
  --dataset context-tw,laborcalc-tw,admincalc-tw --output-dir runs/second \
  --panel-config judges.json --geo-off-verified
```

## Interpret the output

Each dataset writes its own `<output-dir>/<dataset>/result.json` (schema 1.0).
Exit 0 means all selected datasets returned scores without incomplete items.
Exit 1 indicates incomplete results or a dataset failure. An unavailable judge
key stops Context before generation and leaves Calc runnable. Invalid shared
arguments exit 2. Keep output private. Logs can contain prompts and responses.

- [LaborCalc](https://github.com/taiwaneval/laborcalc-tw/tree/878718ba7ef95f34ba9a0c1488e97d54f5f89bb9)
  and [AdminCalc](https://github.com/taiwaneval/admincalc-tw/tree/9031e750fbc850cba69622d74c70b6161c58e225)
  use Inspect AI, direct answers and the requested thinking preset. Temperature is
  zero by default and with `--calc-official-cot`. With `--calc-official-max` it is not sent, and
  `sampling.temperature` is `null`.
  Score is the official public split fraction from aggregate.py with logs as
  its only source. The denominator separates expected, observed, scored and
  control counts. The CLI checks terminal responses for explicit provider
  errors (including HTTP 200 with `finish_reason: "error"`) before integer
  scoring. These samples have no Inspect score. In `items.csv`, `correct`
  is blank for errors, and `error` is `provider_error` or `sample_error`.
  Ordinary wrong answers have `correct=0` and no error. Truncation alone
  does not signal a provider error.
  Official aggregation keeps failed samples in the denominator with zero
  credit. `provider_error_count` counts explicit provider response errors
  within `incomplete_count`, which also includes other errors and missing
  items. Any sample error sets `complete=false` and exit status 1.
  CI and baseline are
  null and judge_panel_status is not_applicable. Inspect logs, index.json and
  items.csv accompany each result.
- Context-TW reports the raw L1 mean multiplied by 100 in `score` (−100 to
  +100). `ci_95` applies to this raw score. The index value in
  `scores_by_level.index_score_scheme_iii` is `max(0, score)` (0 to 100).
  For example, a raw score of −10 gives an index value of 0. If no L1 items
  can be scored, both values are `null`. Check `denominator` and
  `incomplete_count` for coverage. Keep the raw predictions, verdicts,
  scored items and report together.

Scores across datasets measure different tasks.

## Install from source and verify

For development, use a fresh environment and run the following commands.

```sh
git clone https://github.com/taiwaneval/taiwaneval-cli.git
cd taiwaneval-cli
python -m pip install -e '.[all]'
```

Run `python -m unittest discover -s tests` for offline checks.
Run `sh tests/extras.sh` with uv to test isolated installs. With all extras,
`PUBLIC_TESTS=1 python -m unittest discover -s tests` downloads the public
repositories and uses a synthetic loopback endpoint for all model calls.
Its scores test plumbing only.

## License

The CLI is distributed under the
[MIT License](https://github.com/taiwaneval/taiwaneval-cli/blob/main/LICENSE).
Each dataset and dependency retains its own license.
