# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`fuzz`/`fault-replay`、`screen`/`zone-screen`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

片区筛查可直接运行内置验收场景（三种判定 archetype、过期地块只拒绝自身、拆批/乱序/会话一致性、耗时与内存）：

```sh
PYTHONPATH=src python3 -m orchard_spray_rank.cli screen
```

对台账 JSON 清单做筛查并只提交保留地块：

```sh
PYTHONPATH=src python3 -m orchard_spray_rank.cli screen --input /path/zone_request.json --commit --db-path /path/ledger.sqlite3
```
