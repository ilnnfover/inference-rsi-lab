"""Static proof for a narrow class of fixed integer-row selectors, without importing candidates."""

import ast
import hashlib
import re
from pathlib import Path
from types import ModuleType

import node

_CONFIG = "vllm_ascend/ascend_config.py"


def _module(data):
    if any(re.search(rb"coding[=:]", line) for line in data.splitlines()[:2]):
        raise ValueError("不接受自定义守卫源码编码")
    try:
        return ast.parse(data.decode("utf-8"))
    except (SyntaxError, UnicodeError, RecursionError) as exc:
        raise ValueError("无法静态读取守卫源码") from exc


def _check_config(before, after, flag):
    """Removing exactly one default-off field must recover the trusted parent module."""
    original, patched = _module(before), _module(after)
    expected = ast.parse(f"{flag}: bool = False").body[0]
    fields = [
        (cls, field)
        for cls in patched.body
        if isinstance(cls, ast.ClassDef) and cls.name == "AscendConfig"
        for field in cls.body
        if ast.dump(field) == ast.dump(expected)
    ]
    if len(fields) != 1:
        raise ValueError("守卫配置必须只新增一个默认关闭的开关")
    cls, field = fields[0]
    cls.body.remove(field)
    if ast.dump(original) != ast.dump(patched):
        raise ValueError("守卫之外还有配置变更")


def _selector(data, flag, rows):
    """Prove that for every other integer row count, on and off select the same path."""
    module = _module(data)
    match module.body:
        case [
            ast.FunctionDef(
                name=name,
                body=[
                    ast.Return(
                        value=ast.IfExp(body=ast.Constant(value=on), orelse=ast.Constant(value=off))
                    )
                ],
            )
        ] if isinstance(on, str) and isinstance(off, str) and on and off and on != off:
            expected = ast.parse(
                f"def {name}({flag}, rows):\n"
                f"    return {on!r} if {flag} and rows == {rows} else {off!r}"
            )
            if ast.dump(module) == ast.dump(expected):
                return
    raise ValueError("实际守卫未证明只在实测整数行启用，其他输入必须与关闭路径相同")


def check_selector(lab: ModuleType, sub: dict, plan: dict, rows: int) -> str:
    """Bind complete selector and config modules to the retained formal checkout, or refuse."""
    engine = node.workspace_engine(plan["workspace"], lab.NODE_CFG)
    if (
        not engine.is_dir()
        or engine.resolve() != engine
        or plan["environment"]["source"] != str(engine)
    ):
        raise ValueError("缺少原独立复验工作区，无法核对实际守卫")
    if lab.git(engine, "rev-parse", "HEAD").decode().strip() != sub["base_commit"]:
        raise ValueError("原独立复验工作区已切换版本")
    target = Path("vllm_ascend") / sub["target"]
    changed = lab.git(engine, "diff", "--name-only", "HEAD").decode().splitlines()
    if sorted(changed) != sorted([str(target), _CONFIG]) or target.suffix != ".py":
        raise ValueError("无法证明所有变更均受已核对的守卫约束")
    for file in [engine / target, engine / _CONFIG]:
        if file.resolve() != file or not file.is_file():
            raise ValueError("守卫源码不存在或使用符号链接")
    patch = lab.git(engine, "diff", "--binary", "HEAD")
    if (
        hashlib.sha256(patch).hexdigest() != sub["patch_sha256"]
        or lab.git(engine, "ls-files", "--others", "--exclude-standard").strip()
    ):
        raise ValueError("守卫源码已偏离独立复验补丁")
    before = lab.git(engine, "show", "HEAD:" + _CONFIG)
    _check_config(before, (engine / _CONFIG).read_bytes(), sub["flag"])
    data = (engine / target).read_bytes()
    _selector(data, sub["flag"], rows)
    return hashlib.sha256(data).hexdigest()
