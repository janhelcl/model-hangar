#!/usr/bin/env python3
"""Launch a local GGUF or benchmark it with the same inference settings."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "benchmarks/runs"


def read_config(folder, name, suffix=".json"):
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", name):
        raise ValueError(f"Invalid {folder} ID: {name!r}")
    return json.loads((ROOT / folder / (name + suffix)).read_text(encoding="utf-8"))


def integer(value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Expected an integer >= {minimum}, got {value!r}")
    return value


def load_profile(name):
    profile = read_config("deployments", name)
    model = read_config("models", profile["model"], "/model.json")
    hardware = read_config("infra", profile["infra"])
    if profile["runtime"] != "llama.cpp" or model["format"] != "GGUF":
        raise ValueError("This runner supports llama.cpp and GGUF")
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", model["weights_env"]):
        raise ValueError("Invalid weights environment variable")
    cfg, server = profile["inference"], profile["server"]
    for field in ("threads", "batch", "ubatch"):
        integer(cfg[field])
    integer(cfg["gpu_layers"], 0)
    if cfg["ubatch"] > cfg["batch"] or cfg["flash_attention"] not in ("on", "off", "auto"):
        raise ValueError("Invalid batch sizes or flash attention setting")
    if integer(server["port"]) > 65535:
        raise ValueError("Invalid server port")
    integer(server["context"])
    integer(server["parallel"])
    return dict(id=name, deployment=profile, model=model, hardware=hardware)


def load_suite(name):
    suite = read_config("benchmarks/suites", name)
    integer(suite["repetitions"])
    for key in ("prompt_tokens", "generation_tokens", "depths"):
        values = suite[key]
        if not isinstance(values, list) or not values:
            raise ValueError(f"Empty or invalid {key}")
        for value in values:
            integer(value, 0 if key == "depths" else 1)
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate values for {key}")
    return suite


def command(profile, weights, suite=None):
    cfg = profile["deployment"]["inference"]
    args = ["-m", str(weights), "-ngl", str(cfg["gpu_layers"]),
            "-t", str(cfg["threads"]), "-fa", cfg["flash_attention"],
            "-ctk", cfg["cache_k"], "-ctv", cfg["cache_v"],
            "-b", str(cfg["batch"]), "-ub", str(cfg["ubatch"])]
    if cfg.get("tensor_override"):
        args += ["-ot", cfg["tensor_override"]]
    if suite is None:
        server = profile["deployment"]["server"]
        return ["llama-server", *args, "--host", "127.0.0.1",
                "--port", str(server["port"]), "-c", str(server["context"]),
                "-np", str(server["parallel"]), "--alias", profile["id"]]

    def csv(key):
        return ",".join(map(str, suite[key]))

    return ["llama-bench", *args, "-p", csv("prompt_tokens"),
            "-n", csv("generation_tokens"), "-d", csv("depths"),
            "-r", str(suite["repetitions"]), "-o", "json"]


def validate_rows(rows, suite):
    tests = [(n, 0) for n in suite["prompt_tokens"]]
    tests += [(0, n) for n in suite["generation_tokens"]]
    expected = {(p, g, d) for p, g in tests for d in suite["depths"]}
    for row in rows:
        case = (row["n_prompt"], row["n_gen"], row["n_depth"])
        if case not in expected:
            raise ValueError(f"Unexpected or duplicate benchmark case {case}")
        expected.remove(case)
        samples = row["samples_ts"]
        if len(samples) != suite["repetitions"] or any(
            not math.isfinite(s) or s <= 0 for s in samples
        ):
            raise ValueError(f"Invalid throughput samples for {case}")
    if expected:
        raise ValueError(f"Missing benchmark cases: {sorted(expected)}")


def report(records):
    print("| Run (UTC) | Profile | GGUF | Build | Test | Depth | N | Median tok/s | Min–max |")
    print("|---|---|---|---|---|---:|---:|---:|---:|")
    for record in records:
        validate_rows(record["rows"], record["suite"])
        for row in record["rows"]:
            test = f'pp{row["n_prompt"]}' if row["n_prompt"] else f'tg{row["n_gen"]}'
            rates = row["samples_ts"]
            filename = record["weights"].replace("|", "&#124;")
            print(f'| {record["utc"]} | {record["profile"]["id"]} | {filename} '
                  f'| {row["build_commit"]} | {test} | {row["n_depth"]} | {len(rates)} '
                  f'| {statistics.median(rates):.2f} | {min(rates):.2f}–{max(rates):.2f} |')


def benchmark(profile, weights, name, suite, args):
    started = datetime.now(timezone.utc)
    result = subprocess.run(args, check=True, stdout=subprocess.PIPE, text=True)
    rows = json.loads(result.stdout)
    validate_rows(rows, suite)
    for row in rows:
        row["model_filename"] = weights.name
        if not row.get("build_commit"):
            raise ValueError("Missing llama.cpp build ID")
    record = dict(schema=1, utc=started.isoformat(timespec="seconds"), profile=profile,
                  suite_id=name, suite=suite, weights=weights.name, rows=rows)
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f'{started:%Y%m%dT%H%M%S%fZ}-{profile["id"]}-{name}.json'
    with path.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Saved {path.relative_to(ROOT)}", file=sys.stderr)
    report([record])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("check", help="validate all profiles and suites offline")
    for action in ("serve", "bench"):
        child = subs.add_parser(action)
        child.add_argument("profile")
        child.add_argument("--dry-run", action="store_true")
        if action == "bench":
            child.add_argument("--suite", default="baseline")
    subs.add_parser("report", help="compare saved runs").add_argument("runs", type=Path, nargs="+")
    opts = parser.parse_args()
    if opts.action == "check":
        for path in sorted((ROOT / "deployments").glob("*.json")):
            profile = load_profile(path.stem)
            command(profile, "model.gguf")
            print(f'{path.stem}: {profile["model"]["name"]} / {profile["hardware"]["gpu"]}')
        for path in sorted((ROOT / "benchmarks/suites").glob("*.json")):
            load_suite(path.stem)
            print(f"Suite: {path.stem}")
        return
    if opts.action == "report":
        report(json.loads(path.read_text(encoding="utf-8")) for path in opts.runs)
        return
    profile = load_profile(opts.profile)
    suite = load_suite(opts.suite) if opts.action == "bench" else None
    key = profile["model"]["weights_env"]
    value = os.getenv(key)
    weights = Path(value).expanduser().resolve() if value else Path(f"<{key}>")
    args = command(profile, weights, suite)
    if opts.dry_run:
        print(shlex.join(args))
        return
    if not value or weights.suffix.lower() != ".gguf" or not weights.is_file():
        parser.error(f"Set {key} to an existing .gguf file")
    if opts.action == "serve":
        os.execvp(args[0], args)
    else:
        benchmark(profile, weights, opts.suite, suite, args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"hangar: {error}")
