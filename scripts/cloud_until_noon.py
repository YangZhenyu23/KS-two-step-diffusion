"""Keep the rented 4090 working until 2026-12-15 12:00 Asia/Shanghai.

The registered comparison is unchanged: four designs, seeds 88/89/90,
histogram W2, pass if the sensitivity design beats the Latin hypercube
by more than 2 SE. Everything after that is extra, and each extra job
starts only when it can finish before noon.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "fullscale" / "sensitivity_experiment"
DEADLINE = datetime(2026, 12, 15, 12, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
PY = sys.executable


def log(text: str) -> None:
    stamp = datetime.now().astimezone(ZoneInfo("Asia/Shanghai")).strftime("%m-%d %H:%M:%S")
    print(f"[{stamp}] {text}", flush=True)


def left_seconds() -> float:
    return (DEADLINE - datetime.now().astimezone(DEADLINE.tzinfo)).total_seconds()


def fits(seconds: float) -> bool:
    return left_seconds() > seconds + 15 * 60


def queue_running() -> bool:
    found = subprocess.run(["pgrep", "-af", "sensitivity_experiment.py queue"],
                           capture_output=True, text=True)
    lines = [ln for ln in found.stdout.splitlines()
             if "cloud_until_noon" not in ln and "pgrep" not in ln]
    return bool(lines)


def run(args: list[str]) -> int:
    log("run " + " ".join(args))
    started = time.perf_counter()
    result = subprocess.run([PY, "-u", "scripts/sensitivity_experiment.py", *args], cwd=ROOT)
    log(f"exit {result.returncode} after {(time.perf_counter() - started) / 60:.1f} min")
    return result.returncode


def write_report() -> None:
    lines = ["# 云端进度", "",
             f"截止 2026-12-15 12:00，写于 {datetime.now().astimezone(DEADLINE.tzinfo).isoformat(timespec='minutes')}",
             ""]
    verdict = OUT / "verdict.json"
    if verdict.is_file():
        data = json.loads(verdict.read_text(encoding="utf-8"))
        mf = data.get("meanflow", {})
        lines.append(f"注册对比 MeanFlow：delta={mf.get('delta')}  2SE={mf.get('threshold')}  "
                     f"判定={data.get('decision')}")
        if "corrector" in data:
            dp = data["corrector"]
            lines.append(f"修正器：delta={dp.get('delta')}  2SE={dp.get('threshold')}  "
                         f"passed={dp.get('passed')}")
    post = OUT / "posthoc_verdict.json"
    if post.is_file():
        data = json.loads(post.read_text(encoding="utf-8"))
        lines.append(f"尺度归一化事后对比：delta={data.get('delta')}  passed={data.get('passed')}")
    curve = OUT / "curvature_verdict.json"
    if curve.is_file():
        data = json.loads(curve.read_text(encoding="utf-8"))
        lines.append(f"曲率事后对比：delta={data.get('delta')}  passed={data.get('passed')}")
    lines.append("")
    lines.append("已有 MeanFlow 权重：")
    if OUT.joinpath("runs").is_dir():
        for path in sorted(OUT.joinpath("runs").glob("*/seed*/mf_two_param.pt")):
            lines.append(f"- {path.parent.relative_to(OUT)}")
    text = "\n".join(lines) + "\n"
    (OUT / "overnight_report.md").write_text(text, encoding="utf-8")
    log("wrote overnight_report.md")


def train_curvature() -> None:
    """Second-difference design. Recorded earlier, not used for the registered pick."""
    import sys
    sys.path.insert(0, str(ROOT))
    from fullscale.grid import Cell, Config
    from fullscale.sensitivity import SEEDS, common_held_out, min_spacing, select_by_sensitivity
    from fullscale.train import load_cell, train_two_param
    import sensitivity_experiment as exp
    N_TRAIN = exp.N_TRAIN
    _cell = exp._cell
    _dump_points = exp._dump_points
    _load_designs = exp._load_designs
    cmd_score = exp.cmd_score
    reference_rates = exp.reference_rates
    two_se_decision = exp.two_se_decision
    import argparse

    def load_reference(i: int, j: int):
        return load_cell(Cell(i, j))["clouds"]["reference"]

    _scores, curvature = reference_rates(load_reference)
    usable = {key: (0.0 if value is None else float(value)) for key, value in curvature.items()}
    chosen = select_by_sensitivity(usable)
    if len(chosen) != N_TRAIN or min_spacing(chosen) < 0.1053 - 1e-12:
        log(f"curvature design rejected n={len(chosen)}")
        return
    payload = _load_designs()
    lhs = [(int(p["i"]), int(p["j"])) for p in payload["designs"]["lhs"]["points"]]
    held = common_held_out({"curvature": chosen, "lhs": lhs})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "curvature_design.json").write_text(json.dumps({
        "note": "posthoc second-difference design; not the registered comparison",
        "points": _dump_points(chosen),
        "n_held_out": len(held),
    }, indent=2), encoding="utf-8")
    held_path = OUT / "curvature_heldout.json"
    held_path.write_text(json.dumps(_dump_points(held)), encoding="utf-8")
    cells = [_cell(p) for p in chosen]
    config = Config(device="cuda")
    steps = 32_000 * len(cells)
    for seed in SEEDS:
        if not fits(12 * 60):
            log("not enough time for another curvature seed")
            return
        dest = OUT / "runs" / "curvature" / f"seed{seed}"
        if not (dest / "mf_two_param.pt").is_file():
            train_two_param(cells, config, dest, steps=steps, batch_size=4096,
                            seed=seed, cuda_graph=True)
        cmd_score(argparse.Namespace(design="curvature", seed=seed, kind="mf",
                                     workers=4, heldout_json=str(held_path)))
        cmd_score(argparse.Namespace(design="lhs", seed=seed, kind="mf",
                                     workers=4, heldout_json=str(held_path)))
    shape, base = [], []
    for seed in SEEDS:
        sp = OUT / "runs" / "curvature" / f"seed{seed}" / "heldout_mf_curvature_heldout.json"
        lp = OUT / "runs" / "lhs" / f"seed{seed}" / "heldout_mf_curvature_heldout.json"
        # lhs posthoc file may already hold the scale-free comparison. Read the
        # curvature-specific copy written by cmd_score into heldout_mf_posthoc
        # only when that held-out file is the curvature one. Re-score into a
        # distinct name by calling score only if we just wrote it this phase.
        if sp.is_file():
            shape.append(json.loads(sp.read_text())["mean_w2"])
        if lp.is_file():
            base.append(json.loads(lp.read_text())["mean_w2"])
    if len(shape) >= 2 and len(shape) == len(base):
        decision = two_se_decision(shape, base)
        decision["label"] = "posthoc_curvature_vs_lhs"
        (OUT / "curvature_verdict.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
        log(f"curvature delta={decision['delta']:.5f} passed={decision['passed']}")


def extra_seeds() -> None:
    """More seeds on the two registered arms, while noon is still far enough."""
    seed = 91
    while seed <= 110 and fits(12 * 60):
        for design in ("sensitivity", "lhs"):
            if not fits(12 * 60):
                return
            dest = OUT / "runs" / design / f"seed{seed}" / "mf_two_param.pt"
            if dest.is_file():
                continue
            run(["train", "--design", design, "--seed", str(seed),
                 "--cuda-graph", "--device", "cuda"])
            run(["score", "--design", design, "--seed", str(seed), "--kind", "mf"])
        seed += 1


def correct_registered(guess: float) -> float:
    order = [(d, s) for d in ("sensitivity", "lhs", "random", "j") for s in (88, 89, 90)]
    for design, seed in order:
        ckpt = OUT / "runs" / design / f"seed{seed}" / "mf_two_param.pt"
        done = OUT / "runs" / design / f"seed{seed}" / "corrector.pt"
        if not ckpt.is_file() or done.is_file():
            continue
        if not fits(guess):
            log(f"skip corrector {design} seed {seed}: {left_seconds()/3600:.1f} h left, "
                f"last corrector took {guess/3600:.1f} h")
            break
        started = time.perf_counter()
        code = run(["correct", "--design", design, "--seed", str(seed), "--device", "cuda"])
        elapsed = time.perf_counter() - started
        if code == 0:
            guess = max(elapsed, 60.0)
            run(["score", "--design", design, "--seed", str(seed), "--kind", "dp"])
    return guess


def main() -> int:
    log(f"deadline {DEADLINE.isoformat()}  left {left_seconds()/3600:.1f} h")
    while queue_running():
        log("MeanFlow queue still running")
        time.sleep(60)
    log("queue finished")
    for design in ("sensitivity", "lhs", "random", "j"):
        for seed in (88, 89, 90):
            path = OUT / "runs" / design / f"seed{seed}" / "heldout_mf.json"
            if (OUT / "runs" / design / f"seed{seed}" / "mf_two_param.pt").is_file() and not path.is_file():
                run(["score", "--design", design, "--seed", str(seed), "--kind", "mf"])
    guess = correct_registered(4.5 * 3600)
    run(["verdict"])
    write_report()
    if fits(50 * 60):
        run(["posthoc", "--device", "cuda"])
        write_report()
    if fits(50 * 60):
        try:
            train_curvature()
        except Exception as exc:
            log(f"curvature phase failed: {exc}")
        write_report()
    extra_seeds()
    correct_registered(guess)
    run(["verdict"])
    write_report()
    log("schedule reached the last job that still fits before noon")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
