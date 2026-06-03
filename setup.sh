#!/usr/bin/env bash
# setup.sh — 在 AutoDL 无卡模式(¥0.1/h)下跑:装环境 + 下模型 + 验证。
# 不含「起 server / 跑 sweep」——那两步要 GPU,留到有卡模式。
# 用法:无卡模式开机后  bash setup.sh
# 说明:本脚本没法离线测,预期可能逐行 debug;装包和下载都不需要 GPU。
#       无卡模式只有 2GB 内存,万一某步 OOM,把那步挪到有卡模式重跑即可。
set -euo pipefail

# ---------- 路径:全部落数据盘 autodl-tmp,别占系统盘 ----------
WORKDIR=/root/autodl-tmp
MODEL_ID=Qwen/Qwen2.5-7B-Instruct
MODEL_DIR=$WORKDIR/Qwen2.5-7B-Instruct
VLLM_VENV=$WORKDIR/venv-vllm
SGLANG_VENV=$WORKDIR/venv-sglang
PY=3.11

export HF_HOME=$WORKDIR/hf-cache          # 万一改走 HF,缓存也落数据盘
mkdir -p "$WORKDIR"; cd "$WORKDIR"

echo "==== 0. 环境信息(抄进博客「环境与复现」一节) ===="
nvcc --version 2>/dev/null || echo "nvcc 不可见(无卡模式正常)"
nvidia-smi    2>/dev/null || echo "无 GPU(无卡模式正常;起 server 留到有卡模式)"
echo "数据盘空间(venv x2 + 15G 模型,确保 ≥ ~50G 余量):"
df -h "$WORKDIR" | tail -1

echo "==== 1. uv ===="
pip install -q -U uv

echo "==== 2. vLLM venv(独立环境,跟 SGLang 隔开,免 torch/flashinfer 打架) ===="
[ -d "$VLLM_VENV" ] || uv venv "$VLLM_VENV" --python "$PY"
uv pip install --python "$VLLM_VENV/bin/python" -U vllm
uv pip freeze --python "$VLLM_VENV/bin/python" > "$WORKDIR/versions-vllm.txt"

echo "==== 3. SGLang venv ===="
[ -d "$SGLANG_VENV" ] || uv venv "$SGLANG_VENV" --python "$PY"
uv pip install --python "$SGLANG_VENV/bin/python" -U "sglang[all]"
uv pip freeze --python "$SGLANG_VENV/bin/python" > "$WORKDIR/versions-sglang.txt"

echo "==== 4. harness 依赖(orchestrate.py / plot.py 用,装 base 即可) ===="
pip install -q -U pyyaml pandas matplotlib numpy

echo "==== 5. 下模型(ModelScope,阿里自家、域内快) ===="
pip install -q -U modelscope
if [ -z "$(ls -A "$MODEL_DIR" 2>/dev/null)" ]; then
  modelscope download --model "$MODEL_ID" --local_dir "$MODEL_DIR"
else
  echo "模型已存在,跳过:$MODEL_DIR"
fi
# —— HF 备选(域内慢/被墙时,取消注释,走 hf-mirror) ——
# export HF_ENDPOINT=https://hf-mirror.com
# uv pip install --python "$VLLM_VENV/bin/python" -U huggingface_hub
# "$VLLM_VENV/bin/python" -m huggingface_hub download "$MODEL_ID" --local-dir "$MODEL_DIR"

echo "==== 6. 验证(无卡模式只验 import;起 server 要 GPU) ===="
"$VLLM_VENV/bin/python"   -c "import vllm;   print('vllm  ', vllm.__version__)"   || echo "vllm import 失败,有卡模式再试"
"$SGLANG_VENV/bin/python" -c "import sglang; print('sglang', sglang.__version__)" || echo "sglang import 失败,有卡模式再试"

echo "==== 7. 模型文件抽查 ===="
ls -lh "$MODEL_DIR" 2>/dev/null | head
if [ -f "$MODEL_DIR/config.json" ]; then echo "config.json OK"; else echo "缺 config.json,下载没完成,重跑第 5 步"; fi

# —— 可选:把 harness 代码也拉下来(填你的 repo;GitHub 拉不动就用网页上传) ——
git clone https://github.com/aoverb/vllm-vs-sglang-benchmark-tools "$WORKDIR/bench"

cat <<EOF

================== 完成 ==================
接下来:关机 → 有卡模式(4090)开机,然后:

  1) config.yaml 里 model: 指到本地路径
       model: $MODEL_DIR
  2) 压测器要用 vLLM venv 里的 vllm:
       $VLLM_VENV/bin/vllm bench serve ...
     (orchestrate.py 里 bench / launch_cmd 调对应 venv 的可执行文件)
  3) 起第一个 server 后,先看日志里报的 KV 池 token 数:
       vLLM 找 "GPU KV cache size: N tokens"
       SGLang 找 "max_total_tokens=N"
     确认 65536(=64x1024)≤ 它的七成,再放心扫 sweep。
  4) 跑完拷走 results/ → 立刻关机(可在脚本尾加 shutdown 自动关)。
==========================================
EOF
