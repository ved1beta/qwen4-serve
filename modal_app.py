"""Qwen4-35B-A3B on SGLang and vLLM, 1x H200 on Modal.

    ./mx run download.py                                          # CPU only: both checkpoints + GSM8K -> volume
    ./mx run --detach modal_app.py::quality --config vllm-bf16-ref  # sanity + GSM8K (1319) + 32k needle
    ./mx run --detach modal_app.py::bench --config sglang-default   # screen: Poisson sweep, 60 s x 1 seed
    ./mx run --detach modal_app.py::profile --config vllm-default --batch 256
    ./waitrun.sh <engine> <tag>                                    # wait for a detached run, pull it to results/

Every run writes results/<engine>/<stamp>-<tag>/ on the `qwen4-runs` volume: cmd.json, env.json (versions),
selection.txt (backends/kernels the engine picked), server.log, and summary/quality/profile JSON.
"""

import contextlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

import modal

MODELS = {"fp8": "Qwen/Qwen4-35B-A3B-FP8", "bf16": "Qwen/Qwen4-35B-A3B"}
# BREAK-001: the SGLang image ships a non-empty /root/.cache/huggingface, and Modal refuses to mount a volume on a
# non-empty path (the container crash-loops at startup). Mount the weights at /hf instead, for both engines.
HF_CACHE = "/hf"
RUNS = "/root/runs"
GPU = "H200"
# Modal list prices, 2026-12-05: H200 $0.001386/s ($4.99/h). CPU/RAM are billed on top by usage; with the n-gram
# table in host RAM (~21 GB FP8 / ~41 GB BF16) plus the engine, budget ~64 GiB x $0.00000222 + ~4 cores x $0.0000131
# = ~$0.0002/s. The guard uses the sum so it errs toward stopping early.
USD_PER_S = 0.001386 + 0.0002
CONTAINER_T0 = time.time()  # module import ~= container start; billed time also includes ~BOOT_S before this
BOOT_S = 20
PORT = 8000

# Official day-0 images, pinned by manifest digest: the `:qwen4` tags are mutable (both re-pushed 2026-12-04).
IMAGES = {
    "sglang": "lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd",
    "vllm": "vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286",
}


class Budget:
    """Per-run cost guard: every phase asks `can_afford(seconds)` first; the run records what it cost."""

    def __init__(self, usd: float, reserve_s: float = 30, prior_s: float = 0):  # reserve: shutdown + volume commit
        # prior_s: seconds billed to earlier attempts of the same input (Modal restarts a preempted function with
        # the same input; without this each attempt got the whole budget again: BREAK-006).
        self.usd, self.reserve_s, self.prior_s, self.skipped = usd, reserve_s, prior_s, []

    def elapsed_s(self) -> float:
        return self.prior_s + time.time() - CONTAINER_T0 + BOOT_S

    def cost(self) -> float:
        return round(self.elapsed_s() * USD_PER_S, 3)

    def left_s(self) -> float:
        return self.usd / USD_PER_S - self.elapsed_s() - self.reserve_s

    def can_afford(self, seconds: float, what: str = "") -> bool:
        ok = seconds <= self.left_s()
        if not ok and what:
            self.skipped.append(what)
            print(f"budget: skip {what} (needs {seconds:.0f}s, {self.left_s():.0f}s left of ${self.usd})", flush=True)
        return ok


class Progress:
    """BREAK-006: survive preemption. Keyed by Modal's input id, which a restarted attempt keeps. Records seconds
    spent (heartbeat every 30 s, so a preempted attempt under-counts by < 30 s) and finished (rate, seed) rows."""

    def __init__(self):
        import threading

        self.key = modal.current_input_id() or f"local-{int(time.time())}"
        self.path = f"{RUNS}/progress/{self.key}.json"
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        old = json.load(open(self.path)) if os.path.exists(self.path) else {}
        self.prior_s = float(old.get("spent_s", 0))
        self.rows = old.get("rows", [])
        self.attempt = int(old.get("attempt", 0)) + 1
        if self.attempt > 1:
            print(f"progress: attempt {self.attempt} of input {self.key}: earlier attempts spent {self.prior_s:.0f}s, "
                  f"{len(self.rows)} rows done", flush=True)
        self._lock, self._stop, self._budget = threading.Lock(), threading.Event(), None
        self._thread = threading.Thread(target=self._beat, daemon=True)

    def start(self, budget):
        self._budget = budget
        self._write()
        self._thread.start()

    def _write(self):
        with self._lock:
            spent = self._budget.elapsed_s() if self._budget else self.prior_s
            tmp = self.path + ".tmp"
            json.dump({"attempt": self.attempt, "spent_s": spent, "rows": self.rows}, open(tmp, "w"))
            os.replace(tmp, self.path)
            try:
                runs.commit()
            except Exception as e:  # a failed commit must not kill the benchmark; the next beat retries
                print(f"progress: commit failed: {e}", flush=True)

    def _beat(self):
        while not self._stop.wait(30):
            self._write()

    def save_rows(self, rows):
        self.rows = [dict(r) for r in rows]
        self._write()

    def stop(self):
        self._stop.set()
        self._write()


def engine_image(engine: str) -> modal.Image:
    # Bench deps go in without touching the engine's own pins; the build fails if torch/engine versions moved.
    probe = (f"python3 -c 'import torch, {engine}; print(torch.__version__, torch.version.cuda, {engine}.__version__)'")
    return (
        modal.Image.from_registry(IMAGES[engine], setup_dockerfile_commands=[
            "RUN command -v python >/dev/null || ln -sf $(command -v python3) /usr/local/bin/python"])
        .entrypoint([])
        .run_commands(f"{probe} > /opt/versions_before.txt && cat /opt/versions_before.txt",
                      "python3 -m pip install --no-cache-dir datasets aiohttp hf_transfer",
                      f"{probe} > /opt/versions_after.txt && diff /opt/versions_before.txt /opt/versions_after.txt")
        .env({"HF_HOME": HF_CACHE, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
        .add_local_dir("bench", "/root/bench")
        .add_local_dir("serve/patches", "/root/patches")
    )


app = modal.App("qwen4-serve")
hf_cache = modal.Volume.from_name("qwen4-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("qwen4-runs", create_if_missing=True)
VOLS = {HF_CACHE: hf_cache, RUNS: runs}

# JIT/compile caches, one volume per engine: identical kernels get rebuilt on every start otherwise (GigaChat4
# project: ~5 of SGLang's 9 startup minutes were DeepGEMM JIT).
JIT = "/root/jit"
JIT_ENV = {"DG_JIT_CACHE_DIR": f"{JIT}/deep_gemm", "TRITON_CACHE_DIR": f"{JIT}/triton",
           "TORCHINDUCTOR_CACHE_DIR": f"{JIT}/inductor", "VLLM_CACHE_ROOT": f"{JIT}/vllm",
           "FLASHINFER_WORKSPACE_BASE": f"{JIT}/flashinfer",
           # SGLang overrides DG_JIT_CACHE_DIR with its own var at import; set SGLang's too.
           "SGLANG_CACHE_DIR": f"{JIT}/sglang", "SGLANG_DG_CACHE_DIR": f"{JIT}/deep_gemm"}
jit_vols = {e: modal.Volume.from_name(f"qwen4-jit-{e}", create_if_missing=True) for e in ("sglang", "vllm")}


def server_cmd(engine: str, model: str, extra: str) -> list[str]:
    # Only what is needed to serve correctly: no recipe performance flags. Those are tuning steps in configs.py.
    if engine == "sglang":
        cmd = ["python3", "-m", "sglang.launch_server", "--model-path", model, "--trust-remote-code", "--tp", "1",
               "--reasoning-parser", "qwen4", "--host", "127.0.0.1", "--port", str(PORT)]
    elif engine == "vllm":
        cmd = ["vllm", "serve", model, "--trust-remote-code", "--tensor-parallel-size", "1",
               "--reasoning-parser", "qwen4", "--host", "127.0.0.1", "--port", str(PORT)]
    else:
        raise ValueError(engine)
    return cmd + shlex.split(extra)


def record_env(engine: str, out: str):
    """Rule 7: pin everything. Versions as the container actually ran them, not as the image claims."""
    sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
    env = {
        "image": IMAGES[engine], "gpu": sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"),
        "python": sh("python3 -VV"),
        "torch_cuda_engine": sh(f"python3 -c 'import torch, {engine}; print(torch.__version__, torch.version.cuda, "
                                f"{engine}.__version__)'"),
        "engine_git": sh(f"python3 -c 'import {engine}, os; print(os.path.dirname({engine}.__file__))' | "
                         "xargs -I{} git -C {} rev-parse HEAD 2>/dev/null"),
        "flashinfer": sh("python3 -c 'import flashinfer; print(flashinfer.__version__)' 2>&1 | tail -1"),
        "nvcc": sh("nvcc --version 2>/dev/null | tail -1"),
    }
    json.dump(env, open(f"{out}/env.json", "w"), indent=2)
    with open(f"{out}/pip_freeze.txt", "w") as f:
        f.write(sh("python3 -m pip freeze"))
    print("env:", json.dumps(env))


def wait_healthy(proc: subprocess.Popen, timeout_s: float) -> float:
    import requests

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode} during startup (see server.log)")
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                return time.time() - t0
        except requests.RequestException:
            pass
        time.sleep(3)
    raise TimeoutError(f"server not healthy after {timeout_s:.0f}s")


# Rule 6: what the engine actually selected. Lines worth reading at startup, saved per run to selection.txt.
SELECTION = re.compile(r"backend|using |selected|cuda ?graph|capture|kernel|deep_?gemm|cutlass|triton|flashinfer|"
                       r"fa3|flash_?attn|moe|fp8|nvfp4|offload|ple|ngram|indexer|qsa|mamba|ssm|delta|max_running|"
                       r"max_num|max_total|kv cache|context|chunked|prefix|radix|memory|spec|mtp|nextn", re.I)
# Silent-fallback tripwire: any of these = numbers are not the engine's real performance (GigaChat4 BREAK-004).
FALLBACK = re.compile(r"kernels are disabled|falling back|fallback to|fall back|not installed.*(slow|fall)|"
                      r"not supported.*(using|use) |emulat|slow path|reference implementation", re.I)


# Known-harmless matches, each checked by hand once (see BREAKS.md): never a kernel path.
BENIGN = re.compile(r"cap_pixels_per_frame", re.I)


def scan_log(log_path: str, pattern: re.Pattern, limit: int = 400) -> list[str]:
    hits = []
    for line in open(log_path, errors="replace"):
        if pattern.search(line) and "POST /v1" not in line and "Decode batch" not in line and not BENIGN.search(line):
            msg = line.strip()[-240:]
            if msg not in hits:
                hits.append(msg)
        if len(hits) >= limit:
            break
    return hits


@contextlib.contextmanager
def serve(engine: str, model: str, extra: str, tag: str, startup_timeout_s: float = 25 * 60):
    """Start the server, yield (base_url, out_dir, startup_s); always stop it and commit the runs volume."""
    out = f"{RUNS}/{engine}/{time.strftime('%Y%m%d-%H%M%S')}-{tag}"
    os.makedirs(out, exist_ok=True)
    # Leading KEY=VALUE tokens in a config's flags: PATCH=<name> applies serve/patches/<name>.py to the installed
    # engine in this container (asserted anchors + source md5); anything else becomes an environment variable.
    toks, pre = shlex.split(extra), {}
    while toks and re.fullmatch(r"[A-Z_][A-Z0-9_]*=\S*", toks[0]):
        k, v = toks.pop(0).split("=", 1)
        pre[k] = v
    patches = [v for k, v in pre.items() if k == "PATCH"]
    env_extra = {k: v for k, v in pre.items() if k != "PATCH"}
    for name in patches:
        r = subprocess.run(["python3", f"/root/patches/{name}.py"], capture_output=True, text=True)
        print(r.stdout + r.stderr, flush=True)
        if r.returncode != 0:
            raise RuntimeError(f"patch {name} failed")
    cmd = server_cmd(engine, model, shlex.join(toks))
    print("$", shlex.join(cmd), flush=True)
    json.dump({"cmd": cmd, "engine": engine, "model": model, "tag": tag, "image": IMAGES[engine],
               "patches": patches, "env": env_extra},
              open(f"{out}/cmd.json", "w"), indent=2)
    record_env(engine, out)
    t_start = time.time()
    with open(f"{out}/server.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **JIT_ENV, **env_extra})
        try:
            startup = wait_healthy(proc, timeout_s=startup_timeout_s)
            print(f"healthy after {startup:.0f}s", flush=True)
            sel = scan_log(f"{out}/server.log", SELECTION)
            open(f"{out}/selection.txt", "w").write("\n".join(sel))
            print("---- selection (startup log, filtered) ----\n" + "\n".join(sel[-80:]), flush=True)
            jit_vols[engine].commit()  # persist compiled kernels as soon as startup is done
            yield f"http://127.0.0.1:{PORT}", out, startup
        finally:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
            print(f"server wall time {time.time() - t_start:.0f}s")
            runs.commit()
            print(f"artifacts: ./mx volume get qwen4-runs {out.removeprefix(RUNS + '/')}")
            os.system(f"grep -vE 'POST /v1|Decode batch|Prefill batch' {out}/server.log | tail -n 30")


def tokenizer_for(model: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, trust_remote_code=True)


def run_quality(engine: str, model: str, extra: str, tag: str, gsm8k_n: int = 1319, needle_tokens: int = 32768,
                budget_usd: float = 0.9):
    sys.path.insert(0, "/root/bench")
    from gsm8k import run_gsm8k
    from needle import run_needle
    from sanity import run_sanity

    budget = Budget(budget_usd)
    with serve(engine, model, extra, tag, startup_timeout_s=max(60.0, budget.left_s() - 240)) as (url, out, startup):
        res = {"engine": engine, "model": model, "extra": extra, "tag": tag, "startup_s": startup,
               "sanity": run_sanity(url, model)}
        print(json.dumps(res["sanity"], indent=1), flush=True)
        if gsm8k_n and budget.can_afford(150, "gsm8k"):
            res["gsm8k"] = run_gsm8k(url, model, n=gsm8k_n, out_path=f"{out}/gsm8k.jsonl")
            print("GSM8K:", res["gsm8k"], flush=True)
        if needle_tokens and budget.can_afford(90, "needle"):
            nd = run_needle(url, model, tokenizer_for(model), target_tokens=needle_tokens)
            with open(f"{out}/needle.jsonl", "w") as f:
                for r in nd.pop("rows"):
                    f.write(json.dumps(r) + "\n")
            res["needle"] = nd
            print("needle:", nd, flush=True)
        res["fallbacks"] = scan_log(f"{out}/server.log", FALLBACK)
        res["skipped"], res["est_cost_usd"] = budget.skipped, budget.cost()
        json.dump(res, open(f"{out}/quality.json", "w"), indent=2)
        json.dump({"engine": engine, "tag": tag, "kind": "quality", "valid": not res["fallbacks"],
                   "startup_s": startup, "gsm8k": res.get("gsm8k"), "needle": res.get("needle"), "curve": [],
                   "best": None, "kernel_provenance": res["fallbacks"], "est_cost_usd_at_bench_end": budget.cost()},
                  open(f"{out}/summary.json", "w"), indent=2)
        for k in res["fallbacks"]:
            print("  !! fallback?", k[:200])


def run_bench(engine: str, model: str, extra: str, tag: str, rates: str, duration: int, seeds: str,
              input_len: int, output_len: int, long_frac: float, long_input_len: int, prefix_len: int,
              slo: float, tpot_slo: float, gsm8k_n: int, needle_tokens: int = 0, budget_usd: float = 0.5,
              warmup_s: int = 30, drain_s: int = 30):
    sys.path.insert(0, "/root/bench")
    import loadtest
    from gsm8k import run_gsm8k
    from needle import run_needle
    from sanity import run_sanity

    progress = Progress()
    budget = Budget(budget_usd, prior_s=progress.prior_s)
    progress.start(budget)
    rate_list = sorted(float(r) for r in rates.split(","))
    seed_list = [int(x) for x in seeds.split(",")]
    min_bench_s = warmup_s + len(seed_list) * (duration + drain_s + 5)  # at least one rate must still fit
    startup_timeout = max(60.0, budget.left_s() - min_bench_s)
    print(f"budget ${budget_usd}: {budget.left_s():.0f}s usable, startup timeout {startup_timeout:.0f}s", flush=True)
    wl = loadtest.Workload(input_len=input_len, output_len=output_len, prefix_len=prefix_len, long_frac=long_frac,
                           long_input_len=long_input_len)
    summary = {"engine": engine, "model": model, "extra": extra, "tag": tag, "kind": "bench",
               "slo_ttft_p95": slo, "slo_tpot_p95": tpot_slo, "budget_usd": budget_usd,
               "protocol": "final" if duration >= 300 and len(seed_list) >= 2 else "screen"}
    try:
        with serve(engine, model, extra, tag, startup_timeout_s=startup_timeout) as (url, out, startup):
            summary["startup_s"] = startup
            sanity = run_sanity(url, model)
            if not all(x["pass"] for x in sanity):
                raise RuntimeError(f"sanity failed, not benchmarking garbage: {sanity}")
            # Quality gate first, on the same boot: a config that fails it is not worth its load curve.
            if gsm8k_n and budget.can_afford(150 * gsm8k_n / 1319 + 15, f"gsm8k n={gsm8k_n}"):
                summary["gsm8k"] = run_gsm8k(url, model, n=gsm8k_n, out_path=f"{out}/gsm8k.jsonl")
                print("GSM8K:", summary["gsm8k"], flush=True)
            if needle_tokens and budget.can_afford(90, "needle"):
                nd = run_needle(url, model, tokenizer_for(model), target_tokens=needle_tokens)
                with open(f"{out}/needle.jsonl", "w") as f:
                    for r in nd.pop("rows"):
                        f.write(json.dumps(r) + "\n")
                summary["needle"] = nd
                print("needle:", nd, flush=True)
            rows = loadtest.sweep(url, model, model, rate_list, duration, seed_list, wl, f"{out}/sweep.jsonl",
                                  warmup_s=warmup_s, drain_s=drain_s,
                                  can_afford=lambda sec: budget.can_afford(sec, "rate"), stop_ttft=3 * slo,
                                  done=progress.rows, on_row=progress.save_rows)
            summary.update(best=loadtest.max_rate_under_slo(rows, slo, tpot_slo), curve=loadtest.worst_of_seeds(rows))
            summary["kernel_provenance"] = scan_log(f"{out}/server.log", FALLBACK)
            summary["valid"] = not summary["kernel_provenance"]
            summary["skipped"] = budget.skipped
            summary["est_cost_usd_at_bench_end"] = budget.cost()
            summary["attempts"] = progress.attempt
            summary["earlier_attempts_s"] = round(progress.prior_s)
            json.dump(summary, open(f"{out}/summary.json", "w"), indent=2)
            print("BEST:", json.dumps(summary["best"]), "GSM8K:", summary.get("gsm8k"))
            if not summary["valid"]:
                print("!! CHECK: possible fallback kernels:\n  " + "\n  ".join(summary["kernel_provenance"]))
    finally:
        progress.stop()
        print(f"=== est cost ${budget.cost():.3f} (budget ${budget_usd}, {budget.elapsed_s():.0f}s billed incl. "
              f"~{BOOT_S}s boot, attempt {progress.attempt}, earlier attempts {progress.prior_s:.0f}s) ===",
              flush=True)


TRACE_DIR = "/tmp/trace"  # local disk: raw traces are large; only the biggest one is copied to the volume


def run_profile(engine: str, model: str, extra: str, tag: str, batch: int, input_len: int, out_len: int,
                clean_s: float, profile_s: float, budget_usd: float = 0.5):
    """Kernel-level profile of the decode step at a fixed batch size (see bench/profile_decode.py)."""
    import asyncio
    import shutil

    sys.path.insert(0, "/root/bench")
    import loadtest
    import profile_decode as pd

    budget = Budget(budget_usd)
    os.makedirs(TRACE_DIR, exist_ok=True)
    if engine == "vllm":  # vLLM's profiler is configured at launch; GPU kernels only, no Python stacks
        extra += " --profiler-config " + shlex.quote(json.dumps({
            "profiler": "torch", "torch_profiler_dir": TRACE_DIR, "torch_profiler_activities": ["CUDA"],
            "ignore_frontend": True, "torch_profiler_with_stack": False, "torch_profiler_record_shapes": False}))
    hdr = {}
    if engine == "sglang":  # SGLang's /start_profile is an admin endpoint (GigaChat4 project: 403 without a key)
        key = os.urandom(8).hex()
        extra += f" --admin-api-key {key}"
        hdr = {"Authorization": f"Bearer {key}"}

    async def call(sess, path, body=None):
        async with sess.post(f"http://127.0.0.1:{PORT}/{path}", json=body, headers=hdr) as r:
            text = (await r.text())[:200]
            print(path, r.status, text, flush=True)
            if r.status != 200:
                raise RuntimeError(f"{path} -> HTTP {r.status}: {text}")

    async def start(sess):
        await call(sess, "start_profile", {"output_dir": TRACE_DIR, "activities": ["GPU"]} if engine == "sglang" else None)

    async def stop(sess):
        await call(sess, "stop_profile")

    need_s = 60 + clean_s + profile_s + 60
    with serve(engine, model, extra, tag, startup_timeout_s=max(60.0, budget.left_s() - need_s)) as (url, out, _):
        if not budget.can_afford(need_s, "profile"):
            raise RuntimeError("budget exhausted by startup")
        wl = loadtest.Workload(input_len=input_len, output_len=out_len, long_frac=0.0)  # pure decode: no long slice
        prompts = loadtest.make_prompts(tokenizer_for(model), wl, batch, 0)
        t_prof = time.time()
        res = asyncio.run(pd.decode_profile(url, model, prompts, out_len, clean_s, profile_s, start, stop))
        traces = []
        for _ in range(60):  # some engines write the trace after stop returns
            traces = pd.find_traces(TRACE_DIR, t_prof)
            if traces and time.time() - os.path.getmtime(traces[0]) > 5:
                break
            time.sleep(3)
        if not traces:
            raise RuntimeError(f"no trace written to {TRACE_DIR}: {os.listdir(TRACE_DIR)}")
        kernels = pd.load_kernels(traces[0])
        prof = {"engine": engine, "model": model, "tag": tag, "extra": extra, "batch": batch, "input_len": input_len,
                **res, **pd.kernel_table(kernels, steps=res["profiled_steps"])}
        json.dump(prof, open(f"{out}/profile.json", "w"), indent=2)
        if os.path.getsize(traces[0]) < 400e6:  # keep the trace for ui.perfetto.dev
            shutil.copy(traces[0], f"{out}/trace.json" + (".gz" if traces[0].endswith(".gz") else ""))
        pd.print_table(prof)
        print(f"=== est cost ${budget.cost():.3f} (budget ${budget_usd}) ===", flush=True)


def run_profile_full(engine: str, model: str, extra: str, tag: str, prefill_lens: list, decode_batches: list,
                     mixed_batch: int, mixed_lens: list, budget_usd: float = 1.2):
    """One boot: (1) isolated prefill scan -> fixed cost + marginal rate, (2) decode stall caused by one injected
    prompt, (3) kernel traces: isolated prefill at each L, a mixed step, pure decode at each batch.
    Client-side timings come first (no profiler attached); each traced section is independent, so one failing
    profiler call doesn't lose the rest."""
    import asyncio
    import shutil

    import aiohttp

    sys.path.insert(0, "/root/bench")
    import loadtest
    import profile_decode as pd
    import profile_prefill as pp

    budget = Budget(budget_usd)
    os.makedirs(TRACE_DIR, exist_ok=True)
    if engine == "vllm":
        extra += " --profiler-config " + shlex.quote(json.dumps({
            "profiler": "torch", "torch_profiler_dir": TRACE_DIR, "torch_profiler_activities": ["CUDA"],
            "ignore_frontend": True, "torch_profiler_with_stack": False, "torch_profiler_record_shapes": False}))
    hdr = {}
    if engine == "sglang":
        key = os.urandom(8).hex()
        extra += f" --admin-api-key {key}"
        hdr = {"Authorization": f"Bearer {key}"}

    async def call(sess, path, body=None):
        async with sess.post(f"http://127.0.0.1:{PORT}/{path}", json=body, headers=hdr) as r:
            text = (await r.text())[:200]
            print(path, r.status, text, flush=True)
            if r.status != 200:
                raise RuntimeError(f"{path} -> HTTP {r.status}: {text}")

    async def start(sess):
        await call(sess, "start_profile", {"output_dir": TRACE_DIR, "activities": ["GPU"]} if engine == "sglang" else None)

    async def stop(sess):
        await call(sess, "stop_profile")

    def collect(t_prof, name, steps):
        traces = []
        for _ in range(60):
            traces = pd.find_traces(TRACE_DIR, t_prof)
            if traces and time.time() - os.path.getmtime(traces[0]) > 5:
                break
            time.sleep(3)
        if not traces:
            raise RuntimeError(f"no trace in {TRACE_DIR}")
        tab = pd.kernel_table(pd.load_kernels(traces[0]), steps=steps)
        if os.path.getsize(traces[0]) < 400e6:
            shutil.copy(traces[0], f"{out}/trace-{name}.json" + (".gz" if traces[0].endswith(".gz") else ""))
        return tab

    res = {"engine": engine, "model": model, "tag": tag, "extra": extra}

    def save():
        json.dump(res, open(f"{out}/prefill.json", "w"), indent=2)

    tok = tokenizer_for(model)

    def prompts(L, n, seed):
        return loadtest.make_prompts(tok, loadtest.Workload(input_len=L, len_jitter=0.0, long_frac=0.0), n, seed)

    with serve(engine, model, extra, tag, startup_timeout_s=max(60.0, budget.left_s() - 240)) as (url, out, _):
        if not budget.can_afford(200, "profile"):
            raise RuntimeError("budget exhausted by startup")
        # 1. isolated prefill scan (4 prompts per length: 1 warm-up + 3 measured)
        res["scan"] = asyncio.run(pp.prefill_scan(url, model, {L: prompts(L, 4, 1000 + L) for L in prefill_lens}))
        save()
        # 2. mixed stall, plus one traced mixed injection at the smallest length
        L0 = min(mixed_lens)
        holder = {}

        async def mixed():
            return await pp.mixed_stall(
                url, model, prompts(1024, mixed_batch, 7), {L: prompts(L, 4, 2000 + L) for L in mixed_lens},
                profiled=(L0, prompts(L0, 1, 3000)[0], start, stop))
        try:
            t_prof = time.time()
            res["mixed"] = asyncio.run(mixed())
            save()
            res["mixed"]["trace"] = collect(t_prof, f"mixed-bs{mixed_batch}-L{L0}", steps=1)
        except Exception as e:  # noqa: BLE001
            res.setdefault("errors", []).append(f"mixed: {e!r}")
            print("!! mixed:", repr(e), flush=True)
        save()
        # 3. traced isolated prefills
        for L in prefill_lens:
            if not budget.can_afford(60, f"prefill trace {L}"):
                break
            try:
                async def one():
                    async with aiohttp.ClientSession() as s:
                        await start(s)
                        t, _ = await pp._first_token(s, url, model, prompts(L, 1, 4000 + L)[0])
                        await stop(s)
                        return t
                t_prof = time.time()
                ttft = asyncio.run(one())
                res.setdefault("prefill_traces", {})[L] = {"ttft_ms_profiled": round(ttft * 1e3, 1),
                                                           **collect(t_prof, f"prefill-L{L}", steps=1)}
            except Exception as e:  # noqa: BLE001
                res.setdefault("errors", []).append(f"prefill trace {L}: {e!r}")
                print(f"!! prefill trace {L}:", repr(e), flush=True)
            save()
        # 4. traced pure decode
        for B in decode_batches:
            if not budget.can_afford(120, f"decode trace bs{B}"):
                break
            try:
                t_prof = time.time()
                r = asyncio.run(pd.decode_profile(url, model, prompts(1024, B, 5000 + B), 1500, 5, 3, start, stop))
                res.setdefault("decode_traces", {})[B] = {**r, **collect(t_prof, f"decode-bs{B}", r["profiled_steps"])}
            except Exception as e:  # noqa: BLE001
                res.setdefault("errors", []).append(f"decode trace {B}: {e!r}")
                print(f"!! decode trace {B}:", repr(e), flush=True)
            save()
        for k in ("prefill_traces", "decode_traces"):
            for n, t in res.get(k, {}).items():
                print(f"--- {k} {n}: kernels {t['kernel_ms_per_step']} ms, busy {t['gpu_busy_frac']*100:.0f}%, "
                      f"span {t['span_ms']} ms", flush=True)
                for c, ms in t["categories_ms_per_step"].items():
                    print(f"    {c:20s} {ms:8.2f}", flush=True)
        print(f"=== est cost ${budget.cost():.3f} (budget ${budget_usd}) ===", flush=True)


GPU_FN = dict(gpu=GPU, timeout=90 * 60, cpu=4, memory=64 * 1024)
sglang_image, vllm_image = engine_image("sglang"), engine_image("vllm")
SGL = dict(image=sglang_image, volumes={**VOLS, JIT: jit_vols["sglang"]}, **GPU_FN)
VLM = dict(image=vllm_image, volumes={**VOLS, JIT: jit_vols["vllm"]}, **GPU_FN)


@app.function(**SGL)
def quality_sglang(cfg: dict):
    run_quality("sglang", **cfg)


@app.function(**VLM)
def quality_vllm(cfg: dict):
    run_quality("vllm", **cfg)


@app.function(**SGL)
def bench_sglang(cfg: dict):
    run_bench("sglang", **cfg)


@app.function(**VLM)
def bench_vllm(cfg: dict):
    run_bench("vllm", **cfg)


@app.function(**SGL)
def profile_sglang(cfg: dict):
    run_profile("sglang", **cfg)


@app.function(**VLM)
def profile_vllm(cfg: dict):
    run_profile("vllm", **cfg)


@app.function(image=sglang_image, timeout=20 * 60)
def build_check_sglang():
    """CPU only: proves the image builds and imports; prints versions (no GPU spend)."""
    print(open("/opt/versions_after.txt").read())
    os.system("ls -laR /root/.cache/huggingface 2>&1 | head -30; du -sh /root/.cache/huggingface 2>&1")


@app.function(image=sglang_image, timeout=10 * 60, volumes={HF_CACHE: hf_cache})
def src_sglang(cmd: str) -> str:
    """CPU only: run a shell command in the SGLang image (read engine source as actually installed)."""
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return r.stdout + r.stderr[-3000:]


@app.function(image=vllm_image, timeout=10 * 60, volumes={HF_CACHE: hf_cache})
def src_vllm(cmd: str) -> str:
    """CPU only: same, in the vLLM image."""
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return r.stdout + r.stderr[-3000:]


@app.function(image=vllm_image, timeout=20 * 60)
def build_check_vllm():
    print(open("/opt/versions_after.txt").read())


@app.function(**SGL)
def profile_full_sglang(cfg: dict):
    run_profile_full("sglang", **cfg)


@app.function(**VLM)
def profile_full_vllm(cfg: dict):
    run_profile_full("vllm", **cfg)


FNS = {"sglang": {"quality": quality_sglang, "bench": bench_sglang, "profile": profile_sglang,
                  "profile_full": profile_full_sglang},
       "vllm": {"quality": quality_vllm, "bench": bench_vllm, "profile": profile_vllm,
                "profile_full": profile_full_vllm}}


@app.local_entrypoint()
def build_check():
    print("sglang:", build_check_sglang.remote() or "")
    print("vllm:", build_check_vllm.remote() or "")


def _config(name: str):
    from configs import CONFIGS

    c = CONFIGS[name]
    print(f"config {name} [{c.engine}, {c.model}]: {c.change}\n  why: {c.why}\n  flags: {c.extra or '(defaults)'}")
    return c


def _timeout(budget_usd: float) -> int:
    return int(budget_usd / USD_PER_S * 1.25)  # hard backstop: Modal kills the container at budget + 25%


@app.local_entrypoint()
def quality(config: str, gsm8k_n: int = 1319, needle_tokens: int = 32768, budget_usd: float = 0.9):
    c = _config(config)
    FNS[c.engine]["quality"].with_options(timeout=_timeout(budget_usd)).remote(dict(
        model=MODELS[c.model], extra=c.extra, tag=f"q-{config}", gsm8k_n=gsm8k_n, needle_tokens=needle_tokens,
        budget_usd=budget_usd))


@app.local_entrypoint()
def bench(config: str, rates: str = "", duration: int = 60, seeds: str = "0", input_len: int = 1024,
          output_len: int = 300, long_frac: float = 0.10, long_input_len: int = 16384, prefix_len: int = 0,
          slo: float = 1.0, tpot_slo: float = 0.050, gsm8k_n: int = 0, needle_tokens: int = 0,
          budget_usd: float = 0.5):
    """Screen (default): 60 s per rate, seed 0. Final: --duration 300 --seeds 0,1 (needs a bigger budget; ask)."""
    c = _config(config)
    print(f"budget ${budget_usd} -> hard timeout {_timeout(budget_usd)}s")
    FNS[c.engine]["bench"].with_options(timeout=_timeout(budget_usd)).remote(dict(
        model=MODELS[c.model], extra=c.extra, tag=config, rates=rates or c.rates, duration=duration, seeds=seeds,
        input_len=input_len, output_len=output_len, long_frac=long_frac, long_input_len=long_input_len,
        prefix_len=prefix_len, slo=slo, tpot_slo=tpot_slo, gsm8k_n=gsm8k_n, needle_tokens=needle_tokens,
        budget_usd=budget_usd))


@app.local_entrypoint()
def profile(config: str, batch: int = 256, input_len: int = 1024, out_len: int = 1500, clean_s: float = 5,
            profile_s: float = 3, budget_usd: float = 0.5):
    c = _config(config)
    FNS[c.engine]["profile"].with_options(timeout=_timeout(budget_usd)).remote(dict(
        model=MODELS[c.model], extra=c.extra, tag=f"prof-{config}-bs{batch}", batch=batch, input_len=input_len,
        out_len=out_len, clean_s=clean_s, profile_s=profile_s, budget_usd=budget_usd))


@app.local_entrypoint()
def profile_full(config: str, prefill_lens: str = "512,2048,8192,16384", decode_batches: str = "64,192",
                 mixed_batch: int = 64, mixed_lens: str = "2048,8192", budget_usd: float = 1.2):
    c = _config(config)
    ints = lambda x: [int(v) for v in x.split(",")]  # noqa: E731
    FNS[c.engine]["profile_full"].with_options(timeout=_timeout(budget_usd)).remote(dict(
        model=MODELS[c.model], extra=c.extra, tag=f"pf-{config}", prefill_lens=ints(prefill_lens),
        decode_batches=ints(decode_batches), mixed_batch=mixed_batch, mixed_lens=ints(mixed_lens),
        budget_usd=budget_usd))


@app.local_entrypoint()
def src(cmd: str, engine: str = "sglang"):
    print({"sglang": src_sglang, "vllm": src_vllm}[engine].remote(cmd))
