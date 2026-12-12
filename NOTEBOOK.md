# uv相关命令
- uv sync --locked
- uv run --locked python <脚本>
- uv add <包>
- uv remove <包>
- uv lock --upgrade-package <包>
- UV_HTTP_TIMEOUT=600 
- UV_HTTP_RETRIES=10 
- UV_CONCURRENT_DOWNLOADS=2 

# Tensorboard
- uv run --locked tensorboard --logdir logs

# Infantry 单策略多任务

- 配置与结构见 `src/genesis/README.md`。
- 统一训练命令为 `uv run --locked python -m src.genesis.train -e infantry -B 8192 --max-iterations 10000`。
- 双 GPU 训练用 `uv run --locked python -m src.genesis.train -e infantry --num-gpus 2 -B 4096 --max-iterations 10000`，每卡 4096 个环境。
- 评估用 `uv run --locked python -m src.genesis.eval -e infantry --terrain plane`。
- 续训用 `uv run --locked python -m src.genesis.train -e infantry --resume --max-iterations 20000`。双卡时追加 `--num-gpus 2 -B 4096`。
- ONNX 导出用 `uv run --locked python tools/export_onnx.py --exp-name infantry`。
