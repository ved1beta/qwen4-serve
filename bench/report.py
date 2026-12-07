"""Summarize runs pulled from the qwen4-runs volume (results/<engine>/<stamp>-<tag>/summary.json).

    python3 bench/report.py [--tags a,b,c]                 # results table, markdown
    python3 bench/report.py --one results/<engine>/<dir>   # one run, verbose

Per config: highest rate whose *worst seed* meets p95 TTFT <= 1 s AND p95 TPOT <= 50 ms with zero errors, output
tok/s at that rate, and $/M output tokens at Modal's H200 list price. Every row is labeled screen or final.
"""

import argparse
import glob
import json
import os

H200_USD_PER_HR = 4.99  # Modal list price 2026-12-05 ($0.001386/s); GPU only, as $/Mtok is quoted per GPU


def load(tags):
    out = []
    for p in sorted(glob.glob("results/*/*/summary.json")):
        s = json.load(open(p))
        if tags and s["tag"] not in tags:
            continue
        s["_path"] = os.path.dirname(p)
        out.append(s)
    return out


def best_under(curve, ttft_slo, tpot_slo):
    ok = [r for r in curve if r["errors"] == 0 and r["ttft_p95"] is not None and r["ttft_p95"] <= ttft_slo
          and r["tpot_p95"] is not None and r["tpot_p95"] <= tpot_slo]
    return max(ok, key=lambda r: r["rate"]) if ok else None


def usd_per_mtok(out_tok_s):
    return H200_USD_PER_HR / (out_tok_s * 3600) * 1e6


def one(path):
    s = json.load(open(f"{path}/summary.json"))
    print(f"== {s['engine']} {s['tag']} [{s.get('protocol', s.get('kind'))}] valid={s.get('valid')} "
          f"startup={s.get('startup_s', 0):.0f}s cost=${s.get('est_cost_usd_at_bench_end')}")
    if s.get("gsm8k"):
        print("  GSM8K:", s["gsm8k"])
    if s.get("needle"):
        print("  needle:", {k: v for k, v in s["needle"].items() if k != "rows"})
    for r in s.get("curve", []):
        print(f"  rate={r['rate']:>5} ok={r['ok']}/{r['sent']} out_tok/s={r['out_tok_s']:>7} "
              f"ttft_p95={r['ttft_p95'] or float('nan'):.3f} tpot_p95={(r['tpot_p95'] or float('nan')) * 1e3:.1f}ms "
              f"seed={r['seed']}")
    b = s.get("best")
    if s.get("kind") == "bench":
        print("  BEST:", b and (b["rate"], b["out_tok_s"], round(b["ttft_p95"], 3), round(b["tpot_p95"] * 1e3, 1)))
    for k in s.get("kernel_provenance", []):
        print("  !!", k[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slo", type=float, default=1.0)
    ap.add_argument("--tpot-slo", type=float, default=0.050)
    ap.add_argument("--tags", default="")
    ap.add_argument("--one", default="")
    a = ap.parse_args()
    if a.one:
        return one(a.one)
    tags = set(t for t in a.tags.split(",") if t)
    print("| engine | config | protocol | best rate | out tok/s/GPU | p95 TTFT | p95 TPOT | $/Mtok out | GSM8K | "
          "needle 32k | valid | run cost |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in sorted(load(tags), key=lambda s: (s["engine"], s["_path"])):
        b = best_under(s.get("curve", []), a.slo, a.tpot_slo)
        g, nd = s.get("gsm8k"), s.get("needle")
        row = [s["engine"], s["tag"], s.get("protocol", s.get("kind", "?"))]
        if b and s.get("valid"):
            row += [b["rate"], f"{b['out_tok_s']:.0f}", f"{b['ttft_p95']:.2f} s", f"{b['tpot_p95'] * 1e3:.0f} ms",
                    f"${usd_per_mtok(b['out_tok_s']):.3f}"]
        else:
            row += ["-"] * 5
        row += [f"{g['accuracy'] * 100:.2f}%" if g else "-", f"{nd['accuracy'] * 100:.0f}%" if nd else "-",
                {True: "yes", False: "CHECK", None: "?"}[s.get("valid")],
                f"${s['est_cost_usd_at_bench_end']:.2f}" if s.get("est_cost_usd_at_bench_end") else "-"]
        print("| " + " | ".join(str(x) for x in row) + " |")


if __name__ == "__main__":
    main()
