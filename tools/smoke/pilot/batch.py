"""Point the quest pilot at every walkthrough chain (issue #2365, docs/design/quest-pilot.md §7).

For each chain in `crates/fnv-game/walkthrough/` (or the ones named):

1. the headless trace: `fnvtool script run <Data> FalloutNV.esm --schema schemas/fnv
   --actions <chain>` (cached by the chain's and fnvtool's modification times);
2. the pilot: `nvforever --play --load <start> --pilot <chain> --pilot-expect <trace>
   --pilot-campaign --pilot-given --pilot-out <report>`, each game in a home folder of its
   own (a copy of the start save), at most `--jobs` at once, each at most `--minutes`;
3. a summary of every report, worst first: `summary.json` and `summary.md`.

A chain is run from its own `given` state on top of a world that has played the opening
(the start save, `pilot-after-intro` by default: make it once with a campaign of
`intro.actions.json` from `--new-game`). That reaches every chain; what it finds carries the
false alarms a thin `given` brings, so read a divergence against the chain's notes before
calling it a bug. A campaign (`--pilot-campaign` alone, chains in story order) has none.

    python tools/smoke/pilot/batch.py --exe <nvforever.exe> --data <Data> --fnvtool <fnvtool.exe> \
        --home F:/nvf-pilot-home [--jobs 2] [--minutes 30] [--only beyond-the-beef gi-blues]

Player reports stay off: every run passes `--data`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[3]
CHAINS = REPO / "crates" / "fnv-game" / "walkthrough"
AIDS = {
    "NVF_PLAY_TEST_SCRIPT_MENUS": "900",
    "NVF_PLAY_AIDS_FROM_SCRIPTS": "1",
    "NVF_PLAY_TEST_UNATTENDED": "1",
}
# What a finding of each kind weighs in the ranking: a soft lock or a quest that cannot go
# on above the pilot's own trouble.
WEIGHTS = {
    "softlock": 50,
    "no_way_out": 30,
    "unreachable": 20,
    "target_unreachable": 20,
    "never_came": 20,
    "chain_abandoned": 20,
    "player_died": 20,
    "pilot_held": 20,
    "could_not_target": 10,
    "line_not_said": 8,
    "no_conversation": 8,
    "item_not_found": 6,
    "wait_timed_out": 6,
    "step_timed_out": 5,
    "fight_not_won": 3,
    "detour": 1,
    "run_ended": 10,
    "ai_kill_not_done": 8,
    "stuck": 2,
}


def chains(only: list[str], extra: list[str] | None = None) -> list[Path]:
    """The chain files, all or the named ones (name = file name without `.actions.json`):
    the New Vegas ones, and those of each `--chains-dir` (the TTW ones in `walkthrough/ttw`)."""
    every = sorted(CHAINS.glob("*.actions.json"))
    for d in extra or []:
        every += sorted(Path(d).glob("*.actions.json"))
    if not only:
        return every
    names = {n.removesuffix(".actions.json") for n in only}
    picked = [c for c in every if c.name.removesuffix(".actions.json") in names]
    missing = names - {c.name.removesuffix(".actions.json") for c in picked}
    if missing:
        raise SystemExit(f"no such chain: {', '.join(sorted(missing))}")
    return picked


def name_of(chain: Path) -> str:
    return chain.name.removesuffix(".actions.json")


def in_order(todo: list[Path]) -> list[Path]:
    """Each quest's main chain before its variants (`bye-bye-love` before
    `bye-bye-love-dawn`): variants share their main chain's opening, so run side by side
    they stall at the same step; after all the main chains they start once the opening
    has been tried."""
    names = {name_of(c) for c in todo}

    def variant(c: Path) -> bool:
        n = name_of(c)
        return any(n.startswith(m + "-") for m in names if m != n)

    return sorted(todo, key=lambda c: (variant(c), name_of(c)))


_WORD = re.compile(r"(?<![0-9A-Za-z])(0x)?([0-9A-Fa-f]{8})(?![0-9A-Za-z])")


def remap_ids(value, index: list[int | None]):
    """Each 8-hex-digit word whose top byte is a chain plugin's index gets that plugin's
    index in the run's load order (the pilot's `remap_ids`, for the headless trace)."""
    if isinstance(value, str):
        def sub(m: re.Match) -> str:
            word = int(m.group(2), 16)
            top = word >> 24
            to = index[top] if 0 < top < len(index) else None
            return m.group(0) if to is None else (m.group(1) or "") + f"{(to << 24) | (word & 0xFFFFFF):08X}"
        return _WORD.sub(sub, value)
    if isinstance(value, list):
        return [remap_ids(v, index) for v in value]
    if isinstance(value, dict):
        return {k: remap_ids(v, index) for k, v in value.items()}
    return value


def for_load_order(chain: Path, out: Path, order: list[str]) -> Path:
    """The chain with its FormIDs moved to `order` (a mod list's: Tale of Two Wastelands
    puts the DLC masters at other indexes), written under `out/chains`; `plugins` is the
    whole order, so the headless run and the game read it the same way."""
    raw = json.loads(chain.read_text(encoding="utf-8"))
    own = raw.get("plugins") or ["FalloutNV.esm"]
    low = [o.lower() for o in order]
    index = [low.index(n.lower()) if n.lower() in low else None for n in own]
    moved = remap_ids(raw, index)
    moved["plugins"] = order
    dst = out / "chains" / chain.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(moved, indent=1), encoding="utf-8")
    return dst


def launch_command(cmd: list[str], low_load: bool) -> tuple[list[str], dict]:
    """Lower the child's priority without changing the batch's own priority."""
    if not low_load:
        return cmd, {}
    if os.name == "nt":
        return cmd, {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
    # preexec_fn is unsafe with the batch's thread pool. nice execs the tool in the child.
    return ["nice", "-n", "10", *cmd], {}


MAX_SPEED = 12


def pilot_speed(text: str) -> float:
    message = f"speed must be a number from 1 to {MAX_SPEED}"
    try:
        speed = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(message) from error
    if not 1 <= speed <= MAX_SPEED:
        raise argparse.ArgumentTypeError(message)
    return speed


def pilot_options(args: argparse.Namespace, home: Path) -> list[str]:
    low_load = getattr(args, "low_load", False)
    size = getattr(args, "size", None)
    if size is None:
        size = "320x180" if low_load else "640x360"
    speed = getattr(args, "speed", None)
    options = ["--size", size] if size else []
    if low_load:
        options += ["--graphics", "vanilla", "--no-sun-shadows", "--no-grass", "--no-lod"]
        # This home belongs to the low-load job. Keep its bootstrap settings predictable
        # across repeated jobs even if a chain changed a graphics setting in the last run.
        (home / "NVForever.ini").write_text(
            "[Settings]\nanti-aliasing=Off\nsun-shadows=Off\nlight-shadows=Off\n"
            "ambient-occlusion=Off\nbloom=0\nglow=0\nvolumetric-clouds=Off\n"
            "upscaler=Off\nframe-generation=Off\nvoice=0\n"
            + ("frame-cap=60\ndisplay-sync=off\n" if speed and speed > 1 else "frame-cap=60\n"),
            encoding="utf-8",
        )
    if getattr(args, "fast_voice", False):
        options.append("--pilot-fast-voice")
    if getattr(args, "low_render", False):
        options.append("--pilot-low-render")
    if speed is not None:
        options += ["--pilot-speed", str(speed)]
    return options


def headless_trace(chain: Path, out: Path, fnvtool: Path, data: Path, low_load: bool = False) -> Path | None:
    """The chain's headless trace, made again when the chain or fnvtool is newer."""
    trace = out / "traces" / f"{name_of(chain)}.trace.json"
    newest = max(chain.stat().st_mtime, fnvtool.stat().st_mtime)
    if trace.exists() and trace.stat().st_mtime >= newest:
        return trace
    trace.parent.mkdir(parents=True, exist_ok=True)
    # The chain's own plugins (a DLC chain's FormIDs count from them), the base game alone
    # otherwise.
    plugins = json.loads(chain.read_text(encoding="utf-8")).get("plugins") or ["FalloutNV.esm"]
    cmd = [str(fnvtool), "script", "run", str(data), *plugins, "--schema", str(REPO / "schemas" / "fnv"), "--actions", str(chain)]
    cmd, priority = launch_command(cmd, low_load)
    with open(trace, "w", encoding="utf-8") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.DEVNULL, cwd=REPO, **priority).returncode
    return trace if code == 0 else None


def load_order(args: argparse.Namespace) -> list[str]:
    """`--plugins-file`'s plugins in order, or none (each chain's own)."""
    if not getattr(args, "plugins_file", None):
        return []
    return [line.strip() for line in Path(args.plugins_file).read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]


def chain_start(chain: Path, args: argparse.Namespace) -> Path | None:
    try:
        own = json.loads(chain.read_text(encoding="utf-8")).get("save")
    except (OSError, ValueError, AttributeError):
        # Preparation reports the error for this chain without losing its neighbours.
        own = None
    name = own or args.start
    path = Path(args.home) / "saves" / f"{name}.nvfsave"
    return path if name and path.is_file() else None


def reuse_chunks(todo: list[Path], args: argparse.Namespace) -> list[tuple[Path | None, list[Path]]]:
    chunks = []
    for start, group in itertools.groupby(todo, lambda chain: chain_start(chain, args)):
        # A new game has no immutable save to restore. Keep its ordinary launch.
        while chunk := list(itertools.islice(group, args.chunk_size if start else 1)):
            chunks.append((start, chunk))
    return chunks


class ReuseJob(NamedTuple):
    name: str
    chain: Path
    expect: Path | None
    report: Path


def job_environment(home: Path) -> dict[str, str]:
    env = dict(os.environ, NVFOREVER_HOME=str(home), **AIDS)
    # Muted, as every smoke game: the output device plays silence while the sound runs on
    # as heard (engine/nvf-play/src/audio_out.rs); NVF_PLAY_TEST_MUTE=0 here lets it be heard.
    env.setdefault("NVF_PLAY_TEST_MUTE", "1")
    env.pop("NVF_REPORTS", None)
    return env


def run_worker(cmd: list[str], jobs: list[ReuseJob], budget: float, log: Path, **options) -> list[dict]:
    """Consume reports in order, with one wall deadline per unfinished chain."""
    results = []
    began = time.monotonic()
    with log.open("w", encoding="utf-8", errors="replace") as stream:
        try:
            with subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, **options) as process:
                stopped_after_report = False
                while len(results) < len(jobs):
                    code = process.poll()
                    job = jobs[len(results)]
                    now = time.monotonic()
                    facts = {"chain": job.name, "exit": code, "seconds": round(now - began), "trace": bool(job.expect), "log": str(log)}
                    if job.report.is_file():
                        stopped = None
                        try:
                            report = json.loads(job.report.read_text(encoding="utf-8"))
                            if report.get("format") != "fnv.pilot.report/1":
                                raise ValueError("unexpected pilot report format")
                            stopped = next((f["kind"] for f in report.get("findings", [])
                                            if f["kind"] in ("run_ended", "pilot_held")), None)
                            facts["report"] = report
                        except (OSError, ValueError, AttributeError, KeyError, TypeError) as error:
                            facts["error"] = f"report unreadable: {error}"
                        if stopped or stopped_after_report:
                            facts["error"] = f"reuse worker ended on this chain ({stopped})"
                        results.append(facts)
                        if stopped:
                            break
                        began = now
                        continue
                    if code is not None:
                        facts["error"] = f"no report (reuse worker exited with code {code})"
                    elif now - began >= budget:
                        process.kill()
                        process.wait()
                        # The atomic rename can land between the earlier poll and the kill.
                        if job.report.is_file():
                            stopped_after_report = True
                            continue
                        facts["error"] = "no report (reuse worker timed out on this chain)"
                    else:
                        time.sleep(min(0.1, budget - (now - began)))
                        continue
                    results.append(facts)
                    break
                if process.poll() is None:
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        except OSError as error:
            if len(results) < len(jobs):
                job = jobs[len(results)]
                results.append({"chain": job.name, "exit": None, "seconds": round(time.monotonic() - began),
                                "trace": bool(job.expect), "log": str(log), "error": f"reuse worker: {error}"})
    return results


def file_identity(path: Path) -> tuple[int, int] | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino


def run_chunk(start: Path | None, chains: list[Path], args: argparse.Namespace, slot: int) -> list[dict]:
    if start is None:
        try:
            return [run_one(chains[0], args, slot)]
        except (OSError, ValueError, AttributeError) as error:
            return [{"chain": name_of(chains[0]), "exit": None, "seconds": 0, "trace": False,
                     "error": f"could not prepare chain: {error}"}]
    out = Path(args.out).resolve()
    home = (Path(args.home) / f"batch-reuse-{slot}").resolve()
    home.mkdir(parents=True, exist_ok=True)
    # The worker writes ordinary saves under its own home. The immutable input lives
    # beside that directory, so no autosave, quicksave or campaign save can replace it.
    source = home / "input" / start.name
    source.parent.mkdir(exist_ok=True)
    shutil.copyfile(start, source)
    for folder in ("reports", "logs", "manifests"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    order = load_order(args)
    jobs = []
    results = []
    for chain in chains:
        name = name_of(chain)
        report = out / "reports" / f"{name}.report.json"
        try:
            resolved = for_load_order(chain, out, order) if order else chain
            trace = headless_trace(resolved, out, Path(args.fnvtool), Path(args.data), args.low_load)
            jobs.append(ReuseJob(name, resolved.resolve(), trace, report))
        except (OSError, ValueError, AttributeError) as error:
            results.append({"chain": name, "exit": None, "seconds": 0, "trace": False,
                            "error": f"could not prepare chain: {error}"})
    cmd = [str(args.exe), "--data", str(args.data), "--play", "--no-voice", "--no-music"]
    cmd += pilot_options(args, home)
    if args.window_at:
        cmd += [f"--window-at={args.window_at}"]
    if order:
        cmd += ["--plugins", *order]
    if args.save_load:
        cmd += ["--pilot-save-load"]
    known = Path(__file__).with_name("known-differences.json")
    inputs = [start, source, *chains]
    for job in jobs:
        inputs.append(job.chain)
        if job.expect is not None:
            inputs.append(job.expect)
        inputs.append(out / "manifests" / f"reuse-{slot}-{job.name}.json")
    if known.exists():
        cmd += ["--pilot-known", str(known)]
        inputs.append(known)
    protected_paths = {path.resolve() for path in inputs}
    protected_files = {identity for path in inputs if (identity := file_identity(path)) is not None}
    for job in jobs[:]:
        try:
            if job.report.resolve() in protected_paths or file_identity(job.report) in protected_files:
                raise ValueError("report would overwrite another batch file")
            job.report.unlink(missing_ok=True)
        except (OSError, ValueError) as error:
            jobs.remove(job)
            results.append({"chain": job.name, "exit": None, "seconds": 0, "trace": bool(job.expect),
                            "error": f"could not prepare report: {error}"})
    cmd, priority = launch_command(cmd, args.low_load)
    while jobs:
        worker = f"reuse-{slot}-{jobs[0].name}"
        manifest = out / "manifests" / f"{worker}.json"
        manifest.write_text(json.dumps({"start_save": str(source), "chains": [
            {"name": job.name, "chain": str(job.chain), "expect": str(job.expect) if job.expect else None,
             "out": str(job.report), "minutes": args.minutes} for job in jobs
        ]}, indent=1), encoding="utf-8")
        completed = run_worker([*cmd, "--pilot-batch", str(manifest)], jobs, args.minutes * 60,
                               out / "logs" / f"{worker}.log", env=job_environment(home), **priority)
        results.extend(completed)
        jobs = jobs[len(completed):]
    return results


def run_one(chain: Path, args: argparse.Namespace, slot: int) -> dict:
    """One chain in the game: its report (or what went wrong), with the run's facts."""
    name = name_of(chain)
    out = Path(args.out)
    report = out / "reports" / f"{name}.report.json"
    log = out / "logs" / f"{name}.log"
    report.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    order = load_order(args)
    if order:
        chain = for_load_order(chain, out, order)
    low_load = getattr(args, "low_load", False)
    trace = headless_trace(chain, out, Path(args.fnvtool), Path(args.data), low_load)
    # A home of its own for each slot, with the start save in it.
    home = Path(args.home) / (f"batch-low-load-{slot}" if low_load else f"batch-{slot}")
    saves = home / "saves"
    saves.mkdir(parents=True, exist_ok=True)
    start = Path(args.home) / "saves" / f"{args.start}.nvfsave"
    if start.exists():
        shutil.copy2(start, saves / start.name)
    cmd = [str(args.exe), "--data", str(args.data), "--play", "--no-voice", "--no-music", "--run-seconds", str(args.minutes * 60)]
    # A small window, placed, so several batches can be watched side by side.
    cmd += pilot_options(args, home)
    if getattr(args, "window_at", ""):
        cmd += [f"--window-at={args.window_at}"]
    # A chain that names its own start ("save": the intro and new-game chains) begins there:
    # that save if the home has it, else a new game. The intro run from the after-intro
    # save found its quests long past and was abandoned (sweep 2, 2026-11-22).
    own = json.loads(chain.read_text(encoding="utf-8")).get("save")
    if own:
        mine = Path(args.home) / "saves" / f"{own}.nvfsave"
        if mine.exists():
            shutil.copy2(mine, saves / mine.name)
        cmd += ["--load", own] if mine.exists() else ["--new-game"]
    else:
        cmd += ["--load", args.start] if start.exists() else ["--new-game"]
    if order:
        cmd += ["--plugins", *order]
    cmd += ["--pilot", str(chain), "--pilot-campaign", "--pilot-given", "--pilot-out", str(report), "--pilot-minutes", str(args.minutes)]
    if trace:
        cmd += ["--pilot-expect", str(trace)]
    if args.save_load:
        cmd += ["--pilot-save-load"]
    known = Path(__file__).with_name("known-differences.json")
    if known.exists():
        cmd += ["--pilot-known", str(known)]
    env = job_environment(home)
    report.unlink(missing_ok=True)
    cmd, priority = launch_command(cmd, low_load)
    began = time.monotonic()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        try:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=args.minutes * 60 + 300, **priority).returncode
        except subprocess.TimeoutExpired:
            code = None
    facts = {"chain": name, "exit": code, "seconds": round(time.monotonic() - began), "trace": bool(trace), "log": str(log)}
    if report.exists():
        try:
            facts["report"] = json.loads(report.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            facts["error"] = f"report unreadable: {e}"
    else:
        facts["error"] = "no report (the run crashed, timed out or never reached the end)"
    return facts


def summarise(results: list[dict]) -> list[dict]:
    """One row a chain: counts, finding kinds, the weight that ranks it (worst first)."""
    rows = []
    for r in results:
        rep = r.get("report") or {}
        steps = rep.get("steps", [])
        findings = rep.get("findings", [])
        kinds: dict[str, int] = {}
        for f in findings:
            kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
        failed = sum(1 for s in steps if "error" in s)
        softlocks = rep.get("softlocks", 0)
        weight = softlocks * WEIGHTS["softlock"] + sum(WEIGHTS.get(k, 1) * n for k, n in kinds.items()) + 2 * failed + 3 * len(rep.get("divergences", []))
        if "error" in r:
            weight += 100
        rows.append({
            "chain": r["chain"],
            "weight": weight,
            "steps": len(steps),
            "failed": failed,
            "divergences": len(rep.get("divergences", [])),
            "softlocks": softlocks,
            "findings": kinds,
            "headless": rep.get("headless", {}),
            "seconds": r.get("seconds"),
            "error": r.get("error"),
            "first": [f"{f['kind']} (step {f.get('step')}): {f.get('text', '')[:200]}" for f in findings if f["kind"] in ("no_way_out", "unreachable", "target_unreachable", "never_came", "chain_abandoned", "player_died", "pilot_held")][:3],
        })
    rows.sort(key=lambda x: (-x["weight"], x["chain"]))
    return rows


def markdown(rows: list[dict]) -> str:
    lines = [
        "# Quest pilot batch",
        "",
        f"{len(rows)} chains. Worst first; weight = soft locks and findings that stop a quest above the pilot's own trouble.",
        "",
        "| chain | weight | steps | failed | divergences | soft locks | findings | done the headless way |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        kinds = ", ".join(f"{k} {n}" for k, n in sorted(r["findings"].items())) or "-"
        headless = ", ".join(f"{k} {n}" for k, n in sorted(r["headless"].items())) or "-"
        lines.append(f"| {r['chain']} | {r['weight']} | {r['steps']} | {r['failed']} | {r['divergences']} | {r['softlocks']} | {kinds} | {headless} |")
    lines += ["", "## What stops a quest", ""]
    for r in rows:
        if r["error"] or r["first"]:
            lines.append(f"- **{r['chain']}**: " + "; ".join(([r["error"]] if r["error"] else []) + r["first"]))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--exe", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--fnvtool", required=True)
    ap.add_argument("--home", required=True, help="the pilot's NVForever home (never the player's): holds the start save")
    ap.add_argument("--size", help="window size, WxH (default 640x360, or 320x180 with --low-load); empty for the game's own")
    ap.add_argument("--low-load", action="store_true", help="reduce rendering settings and lower game and trace process priority")
    ap.add_argument("--fast-voice", action="store_true", help="shorten the pilot's silent dialogue")
    ap.add_argument("--low-render", action="store_true", help="draw fewer frames without slowing pilot ticks")
    ap.add_argument("--speed", type=pilot_speed, help=f"pilot simulation multiplier from 1 to {MAX_SPEED}")
    ap.add_argument("--fast", action="store_true", help="enable low load, fast voice, low render and 2x speed (overridable with --speed)")
    ap.add_argument("--window-at", default="", help="where the game window's top-left corner goes, X,Y on the desktop (a batch each its own place)")
    ap.add_argument("--start", default="pilot-after-intro", help="save to start each chain from (in <home>/saves); empty for a new game. A named save that is missing stops the batch")
    ap.add_argument("--out", default=str(REPO / "target" / "pilot-batch"))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--minutes", type=int, default=40)
    ap.add_argument("--reuse-process", action="store_true", help="reuse a game process for chains with the same start save")
    ap.add_argument("--chunk-size", type=int, default=16, help="maximum chains in each reused process (default 16)")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--skip-fail", action="store_true", help="leave out the fail-* chains (a quest's failure paths)")
    ap.add_argument("--save-load", action="store_true", help="the game's state through a save and a load before each milestone")
    ap.add_argument("--chains-dir", action="append", default=[], help="another folder of chains, beside crates/fnv-game/walkthrough (e.g. its ttw/ folder for Tale of Two Wastelands)")
    ap.add_argument("--plugins-file", help="a load order of its own, one plugin a line (a mod list merged by mo2_merge.py: Tale of Two Wastelands); the chains' FormIDs are moved to it")
    ap.add_argument("--resume", action="store_true", help="keep the chains that already have a report in --out; run the others")
    args = ap.parse_args(argv)
    if args.reuse_process and (args.chunk_size < 1 or args.minutes < 1):
        ap.error("--reuse-process requires positive --chunk-size and --minutes")
    if args.fast:
        args.low_load = args.fast_voice = args.low_render = True
        if args.speed is None:
            args.speed = 2.0
    # A missing start save once let a batch fall back to a new game without a word: every
    # chain then began in Doc Mitchell's house with the controls held (2026-11-17).
    if args.start and not (Path(args.home) / "saves" / f"{args.start}.nvfsave").exists():
        print(f"pilot batch: no start save {Path(args.home) / 'saves' / (args.start + '.nvfsave')}: copy one in, or pass --start '' for a new game", file=sys.stderr)
        return 2
    todo = [c for c in chains(args.only, args.chains_dir) if not (args.skip_fail and c.name.startswith("fail-"))]
    if args.reuse_process and len({name_of(c) for c in todo}) != len(todo):
        ap.error("--reuse-process requires unique chain names")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    if args.resume:
        kept = [c for c in todo if (out / "reports" / f"{name_of(c)}.report.json").exists()]
        for c in kept:
            rep = json.loads((out / "reports" / f"{name_of(c)}.report.json").read_text(encoding="utf-8"))
            results.append({"chain": name_of(c), "report": rep, "kept": True})
        todo = [c for c in todo if c not in kept]
        print(f"pilot batch: {len(kept)} chains kept from an earlier run", flush=True)
    todo = in_order(todo)
    print(f"pilot batch: {len(todo)} chains, {args.jobs} at once, at most {args.minutes} min each; out {out}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        free = list(range(args.jobs))
        futures = {}
        pending = list(reuse_chunks(todo, args) if args.reuse_process else todo)
        while pending or futures:
            while pending and free:
                slot = free.pop()
                item = pending.pop(0)
                if args.reuse_process:
                    start, chunk = item
                    future = pool.submit(run_chunk, start, chunk, args, slot)
                else:
                    future = pool.submit(run_one, item, args, slot)
                futures[future] = slot
            done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                free.append(futures.pop(fut))
                batch = fut.result()
                for r in batch if args.reuse_process else [batch]:
                    results.append(r)
                    rep = r.get("report") or {}
                    print(f"{r['chain']}: {len(rep.get('steps', []))} steps, {len(rep.get('findings', []))} findings, {len(rep.get('divergences', []))} divergences, {rep.get('softlocks', 0)} soft locks{' — ' + r['error'] if 'error' in r else ''}", flush=True)
                rows = summarise(results)
                (out / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
                (out / "summary.md").write_text(markdown(rows), encoding="utf-8")
    print(f"pilot batch: summary in {out / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
