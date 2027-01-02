"""Local research handoff. Never promotes or publishes a MOD."""

from rsi_lab.core import node, r11
from rsi_lab.delivery.ops import destination


def report(args, config):
    if args.action == "pack":
        if not args.out or not args.screen:
            raise ValueError("pack 需要 --out 和 --screen")
        if args.out.exists() or args.out.is_symlink():
            raise ValueError("请为研究包指定新目录")
    elif any(getattr(args, key, None) for key in ("out", "replay", "component")):
        raise ValueError("--out、--replay 和 --component 仅用于 pack")
    workspace = args.workspace
    folder = node.workspace_engine(workspace, config).parent
    runtime = r11.identity(folder)
    gate = runtime["mod"] and runtime["mod"]["id"] == r11.GATE
    component = r11.component_evidence(runtime)
    status = dict(
        workspace=workspace,
        runtime=runtime,
        status="research",
        promoted=False,
        rsi_ops=destination(runtime["mod"]),
        component_evidence=component,
        report="examples/r11_gate/README.md" if gate else None,
        plan=str(folder / "launch-command.json"),
        next_step="复核 48 行回退，服务收益与质量仍需配对验证"
        if component
        else "没有相同配置的组件记录，请核对安装包与启动计划",
    )
    if getattr(args, "screen", None):
        from rsi_lab.core.r11_trace import screen

        control, before, after = args.screen
        status["screen"] = screen(
            node.workspace_engine(control, config).parent, folder, before, after
        )
    if args.action == "pack":
        from rsi_lab.delivery.bundle import pack

        return pack(args, folder, status["screen"])
    if args.action == "handoff":
        status.update(
            source="examples/r11_gate/rsi_gate"
            if gate
            else r11._read(folder / "r11.json").get("wheel"),
            config=str(folder / "r11.json"),
            activation="--plugin 与 --wheel 指定安装，--enable 显式启用",
            rollback="移除 --enable，用新输出目录重新启动并捕图",
        )
    return status
