#!/usr/bin/env python3
"""
跨引擎 serving benchmark 编排器。

对 config 里的每个 engine:
  (可选)拉起 server → 轮询 health → 扫一组 request-rate
  → 每档调 `vllm bench serve` 把结果存成 JSON → (若由本脚本拉起)关掉 server。

压测器固定 `vllm bench serve --backend openai-chat`,只换 --base-url,
保证两引擎的客户端请求路径字节级一致(见 config.yaml 注释)。

依赖: pip install pyyaml ; 以及 pip install "vllm[bench]"
用法: python orchestrate.py --config config.yaml
"""
import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml


def wait_health(url: str, timeout: int) -> bool:
    """轮询 GET url 直到 200 或超时。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def launch_server(cmd: str) -> subprocess.Popen:
    """在新进程组里起 server,方便整组回收(vllm serve 会 fork worker)。"""
    print(f"[launch] {cmd}", flush=True)
    return subprocess.Popen(cmd, shell=True, start_new_session=True)


def kill_group(proc: subprocess.Popen) -> None:
    """SIGTERM 整个进程组,等不动就 SIGKILL —— Setpgid 同理。"""
    if proc is None or proc.poll() is not None:
        return
    pgid = os.getpgid(proc.pid)
    os.killpg(pgid, signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(pgid, signal.SIGKILL)


def rate_to_tag(rate) -> str:
    """request_rate 落地成字符串;inf / .inf / float('inf') 都归一成 'inf'。"""
    s = str(rate).lower()
    return "inf" if s in ("inf", "infinity", ".inf") else str(rate)


def bench_one(cfg: dict, engine: dict, rate, outdir: Path) -> None:
    """跑一档 request-rate。"""
    b = cfg["bench"]
    tag = rate_to_tag(rate)
    fname = f"{engine['name']}_rr{tag}.json"
    cmd = [
        "vllm", "bench", "serve",
        "--backend", b["backend"],
        "--base-url", engine["base_url"],
        "--endpoint", b["endpoint"],
        "--model", cfg["model"],
        "--dataset-name", b["dataset_name"],
        "--random-input-len", str(b["random_input_len"]),
        "--random-output-len", str(b["random_output_len"]),
        "--num-warmups", str(b["num_warmups"]),
        "--num-prompts", str(b["num_prompts"]),
        "--request-rate", tag,
        "--max-concurrency", str(b["max_concurrency"]),
        "--seed", str(b["seed"]),
        "--save-result",
        "--result-dir", str(outdir),
        "--result-filename", fname,
    ]
    if b.get("ignore_eos", True):
        cmd.append("--ignore-eos")
    print(f"[bench] {engine['name']} rate={tag}", flush=True)
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        print(f"[warn] bench rc={rc} (engine={engine['name']} rate={tag})",
              file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    outdir = Path(cfg.get("results_dir", "results"))
    outdir.mkdir(parents=True, exist_ok=True)
    rates = cfg["bench"]["request_rates"]

    for engine in cfg["engines"]:
        proc = None
        try:
            launch_cmd = engine.get("launch_cmd")
            if launch_cmd:
                proc = launch_server(launch_cmd.format(model=cfg["model"]))
                health = engine["base_url"] + engine.get("health_path", "/health")
                if not wait_health(health, cfg.get("health_timeout_sec", 600)):
                    print(f"[error] {engine['name']} 没等到 health,跳过", file=sys.stderr)
                    continue
                print(f"[ready] {engine['name']}", flush=True)
            else:
                print(f"[assume-running] {engine['name']} @ {engine['base_url']}", flush=True)

            for rate in rates:
                bench_one(cfg, engine, rate, outdir)
        finally:
            if proc is not None:
                kill_group(proc)
                print(f"[down] {engine['name']}", flush=True)


if __name__ == "__main__":
    main()
