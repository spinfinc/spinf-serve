"""Score option log-probs with the Qwen4 MoE stack (the slow correct path), from the command line, without the server.

    python scripts/qwen4_score.py score  --model-dir DIR jobs.json [--out lp.json]
        jobs.json: [{"id": "j0", "prompts": ["...", ...], "options": [[" A", " B"], ...]}, ...] (spinf_serve.scorer.Job)
        -> {"j0": {"logprobs": [[lp, lp], ...], "packed_tokens": n}, ...}
    python scripts/qwen4_score.py parity --model-dir DIR fixture.json [--out report.json]
        fixture.json: [{"prompt": "...", "options": [" A", ...], "lp": {" A": -1.2, ...}, "set": "name", ...}, ...]: views with a
        reference log-prob per option (e.g. vLLM's exact reads); prints the per-set correlation of the raw log-probs, the mean
        and max |delta|, the argmax agreement and the worst views
    python scripts/qwen4_score.py invariance --model-dir DIR fixture.json [--n 24]
        the first n views scored alone, packed together and packed in reverse order: reports whether the log-probs are
        bit-identical (docs/BATCH_INVARIANCE.md)

Options: --budget (token budget, default 8192), --layers (debug: the first n layers), --stack-options "k=v,...".
"""

import argparse
import json
import math
import sys
import time


def make_scorer(args):
    from spinf_serve.config import EngineConfig
    from spinf_serve.scorer import Scorer

    cfg = EngineConfig(
        model_dir=args.model_dir,
        token_budget=args.budget,
        max_tokens=args.budget,
        compile=False,
        media=False,
        layers=args.layers,
        warmup="none",
        stack_options=args.stack_options,
    )
    t0 = time.perf_counter()
    sc = Scorer(cfg, args.device)
    print(
        f"loaded {len(sc.model.layers)} layers in {time.perf_counter() - t0:.1f} s, {sc.model._device_bytes / 2**30:.2f} GiB on the card",
        file=sys.stderr,
    )
    return sc


def score_jobs(sc, items):
    from spinf_serve.scorer import Job

    jobs = [Job(it["id"], it["prompts"], it["options"]) for it in items]
    t0 = time.perf_counter()
    res = sc.score(jobs)
    dt = time.perf_counter() - t0
    toks = sum(r.packed_tokens for r in res.values())
    print(f"scored {len(jobs)} jobs, {toks} packed tokens in {dt:.1f} s ({toks / dt:.0f} tok/s wall)", file=sys.stderr)
    return res


def cmd_score(args):
    sc = make_scorer(args)
    with open(args.input) as f:
        items = json.load(f)
    res = score_jobs(sc, items)
    out = {k: {"logprobs": r.logprobs, "packed_tokens": r.packed_tokens} for k, r in res.items()}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
    else:
        json.dump(out, sys.stdout, indent=1)


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sxy / (sx * sy) if sx and sy else float("nan")


def cmd_parity(args):
    sc = make_scorer(args)
    with open(args.input) as f:
        views = json.load(f)
    if args.n:
        views = views[: args.n]
    items = [{"id": f"v{i}", "prompts": [v["prompt"]], "options": [v["options"]]} for i, v in enumerate(views)]
    torch = sc.torch
    torch.cuda.reset_peak_memory_stats()
    res = score_jobs(sc, items)
    print(
        f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB; GPU busy {sc.stats.busy_s:.1f} s for {sc.stats.tokens} tokens"
        f" ({sc.stats.tokens / max(sc.stats.busy_s, 1e-9):.0f} tok/s)",
        file=sys.stderr,
    )
    rows = []
    for i, v in enumerate(views):
        ours = res[f"v{i}"].logprobs[0]
        ref = [v["lp"][o] for o in v["options"]]
        rows.append(
            {"i": i, "set": v.get("set", ""), "ours": ours, "ref": ref, "options": v["options"], "n_tokens": res[f"v{i}"].packed_tokens}
        )
    report = {}
    for name in sorted({r["set"] for r in rows}) + ["all"]:
        sub = [r for r in rows if name == "all" or r["set"] == name]
        xs = [x for r in sub for x in r["ours"]]
        ys = [y for r in sub for y in r["ref"]]
        d = [abs(x - y) for x, y in zip(xs, ys, strict=True)]
        agree = sum(
            max(range(len(r["ours"])), key=r["ours"].__getitem__) == max(range(len(r["ref"])), key=r["ref"].__getitem__) for r in sub
        )
        report[name] = {
            "views": len(sub),
            "options": len(xs),
            "corr": pearson(xs, ys),
            "mean_abs_delta": sum(d) / len(d),
            "max_abs_delta": max(d),
            "argmax_agree": agree / len(sub),
        }
        print(
            f"{name:12s} views {len(sub):4d} options {len(xs):4d} corr {report[name]['corr']:.5f}"
            f" mean|d| {report[name]['mean_abs_delta']:.4f} max|d| {max(d):.3f} argmax {agree}/{len(sub)}"
        )
    worst = sorted(rows, key=lambda r: -max(abs(x - y) for x, y in zip(r["ours"], r["ref"], strict=True)))[:8]
    for r in worst:
        print(
            f"  worst: view {r['i']} ({r['set']}, {r['n_tokens']} tokens) ours {[round(x, 3) for x in r['ours']]}"
            f" ref {[round(y, 3) for y in r['ref']]} {r['options']}"
        )
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"summary": report, "rows": rows}, f, indent=1)


def cmd_invariance(args):
    sc = make_scorer(args)
    with open(args.input) as f:
        views = json.load(f)
    views = views[:: max(1, len(views) // args.n)][: args.n]  # spread over the fixture: short and long prompts alike
    items = [{"id": f"v{i}", "prompts": [v["prompt"]], "options": [v["options"]]} for i, v in enumerate(views)]
    alone = {}
    for it in items:
        alone.update({k: r.logprobs for k, r in score_jobs(sc, [it]).items()})
    packed = {k: r.logprobs for k, r in score_jobs(sc, items).items()}
    reverse = {k: r.logprobs for k, r in score_jobs(sc, items[::-1]).items()}
    bad = 0
    worst = 0.0
    for k in alone:
        for other in (packed, reverse):
            for a, b in zip(alone[k][0], other[k][0], strict=True):
                if a != b:
                    bad += 1
                    worst = max(worst, abs(a - b))
    n = sum(len(v[0]) for v in alone.values()) * 2
    print(
        f"invariance: {n - bad}/{n} reads bit-identical alone vs packed vs reversed" + (f"; largest difference {worst:.3g}" if bad else "")
    )
    return bad == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("score", "parity", "invariance"))
    ap.add_argument("input")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--budget", type=int, default=8192)
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--stack-options", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--n", type=int, default=0)
    args = ap.parse_args(argv)
    if args.command == "score":
        cmd_score(args)
    elif args.command == "parity":
        cmd_parity(args)
    else:
        if not args.n:
            args.n = 24
        sys.exit(0 if cmd_invariance(args) else 1)


if __name__ == "__main__":
    main()
