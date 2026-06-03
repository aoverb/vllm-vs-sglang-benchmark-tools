#!/usr/bin/env python3
"""
读 results/*.json(vllm bench serve 的输出),画 throughput–latency 曲线。
每个引擎一条线;x = 实测请求吞吐,y = p99 TTFT / p99 TPOT。

注意: vllm bench serve 的 JSON key 名随版本会变。_get 里给了几个候选名兜底;
若某文件缺字段,会打印它实际有的 key,照真实输出改 _get 的候选即可。

依赖: pip install matplotlib
用法: python plot.py [results_dir]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def _get(d: dict, *names):
    for n in names:
        if d.get(n) is not None:
            return d[n]
    return None


def load(outdir: str):
    # engine -> list of (throughput, p99_ttft_ms, p99_tpot_ms)
    data = defaultdict(list)
    for f in sorted(Path(outdir).glob("*.json")):
        d = json.loads(f.read_text())
        thr = _get(d, "request_throughput", "request_throughput_req_s")
        ttft = _get(d, "p99_ttft_ms", "p99_ttft")
        tpot = _get(d, "p99_tpot_ms", "p99_tpot")
        if None in (thr, ttft, tpot):
            print(f"[skip] {f.name}: 缺字段, 实际 keys = {list(d)[:25]}", file=sys.stderr)
            continue
        engine = f.stem.rsplit("_rr", 1)[0]   # 文件名形如 vllm_rr4 / sglang_rrinf
        data[engine].append((thr, ttft, tpot))
    for e in data:
        data[e].sort()                        # 按吞吐排序,曲线才连得对
    return data


def main() -> None:
    outdir = sys.argv[1] if len(sys.argv) > 1 else "results"
    data = load(outdir)
    if not data:
        print("没有可用结果", file=sys.stderr)
        sys.exit(1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for engine, rows in data.items():
        x = [r[0] for r in rows]
        ax1.plot(x, [r[1] for r in rows], marker="o", label=engine)
        ax2.plot(x, [r[2] for r in rows], marker="o", label=engine)
    ax1.set(xlabel="request throughput (req/s)", ylabel="p99 TTFT (ms)",
            title="TTFT vs throughput")
    ax2.set(xlabel="request throughput (req/s)", ylabel="p99 TPOT (ms)",
            title="TPOT vs throughput")
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    out = Path(outdir) / "compare.png"
    fig.savefig(out, dpi=140)
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
