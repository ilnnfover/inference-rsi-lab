# 贡献指南

从最新主分支创建工作分支。每次只解决一个实际问题，在 PR 中说明用户可见变化、验证结果、未测范围和回滚方法。按[代码导航](ARCHITECTURE.md)放置实现，遵守[开发约定](CODING_STANDARDS.md)。

## 本地检查

```bash
python -m pip install -e '.[dev]'
pytest -n auto tests -q
ruff check rsi_lab tools tests lab.py
git diff --check
```

测试使用离线样例。修改设备调用时，加测失败后释放锁和保留现场。修改证据判定时，提供拒绝错误输入的回归测试。改动 CLI 同步更新帮助、README 和示例。

有同条件双卡窗口时，按[说明](docs/profiling.md)只读重放，比较身份、每卡命中、回退耗时和结论。不要为文档改动重复占卡。原始数据、工作区和节点配置留在本机。
