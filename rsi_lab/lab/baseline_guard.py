"""Static checks for fixed row selectors and guarded tensor calls. Never import a candidate."""

import ast
import hashlib
import re
from pathlib import Path
from types import ModuleType

import catalog
import node

_CONFIG = "vllm_ascend/ascend_config.py"


def _module(data):
    if any(re.search(rb"coding[=:]", line) for line in data.splitlines()[:2]):
        raise ValueError("不接受自定义守卫源码编码")
    try:
        return ast.parse(data.decode("utf-8"))
    except (SyntaxError, UnicodeError, RecursionError) as exc:
        raise ValueError("无法静态读取守卫源码") from exc


def _check_config(before, after, flag, reuse):
    """Require one default-off field. A patched config may only add this field."""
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
    if reuse:
        if after.count(flag.encode()) != 1:
            raise ValueError("空补丁配置存在额外开关引用")
        return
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


def _condition(flag, tensor, layout):
    """Match the short-circuit order, decode metadata and exact tensor predicates."""
    # All interpolated fields are identifiers or already validated integer dimensions.
    if layout["dtype"] not in ("bfloat16", "float16"):
        raise ValueError("守卫仅支持 BF16 或 FP16 实测布局")
    shape, stride = tuple(layout["shape"]), tuple(layout["stride"])
    expr = f"""(
        get_ascend_config().{flag}
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
        and get_forward_context().batch_descriptor is not None
        and get_forward_context().batch_descriptor.uniform
        and attn_metadata is not None
        and attn_metadata.num_prefills == 0
        and attn_metadata.spec_sequence_masks is None
        and attn_metadata.num_actual_tokens == {shape[0]}
        and {tensor}.device.type == 'npu'
        and {tensor}.dtype == torch.{layout["dtype"]}
        and {tensor}.shape == {shape}
        and {tensor}.stride() == {stride}
    )"""
    return ast.parse(expr, mode="eval").body


def _operator(module, flag, layout):
    """Only a single leading guard in a module with the original imports and fallback."""
    required = ast.parse(
        "import torch\n"
        "from vllm.config.compilation import CUDAGraphMode\n"
        "from vllm.forward_context import get_forward_context\n"
        "from vllm_ascend.ascend_config import get_ascend_config"
    )
    if sorted(map(ast.dump, module.body[:-1])) != sorted(map(ast.dump, required.body)):
        raise ValueError("无法核实张量守卫的导入与绑定")
    match module.body[-1]:
        case (
            ast.FunctionDef(
                args=ast.arguments(
                    args=[ast.arg(arg=tensor), ast.arg(arg="attn_metadata")],
                    posonlyargs=[],
                    kwonlyargs=[],
                    vararg=None,
                    kwarg=None,
                    defaults=[],
                ),
                decorator_list=[],
                body=[ast.If(test=test, body=[ast.Return(value=call)], orelse=[]), ast.Return()],
            ) as function
        ):
            if tensor in {"torch", "get_forward_context", "CUDAGraphMode", "get_ascend_config"}:
                raise ValueError("守卫输入覆盖了已核对的绑定")
            if ast.dump(test) != ast.dump(_condition(flag, tensor, layout)):
                raise ValueError("守卫必须精确限定 FULL Decode、有效 token、形状和布局")
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                op = call.func.attr
                expected = ast.parse(f"torch.ops._C_ascend.{op}({tensor})", mode="eval")
                if not op.startswith("_") and ast.dump(call) == ast.dump(expected.body):
                    return function
    raise ValueError("守卫只允许在原回退前直接返回已审查的单输入算子")


def _tensor_selector(before, data, flag, layout, reuse):
    module = _module(data)
    function = _operator(module, flag, layout)
    if function.name in {"torch", "get_forward_context", "CUDAGraphMode", "get_ascend_config"}:
        raise ValueError("守卫函数覆盖了已核对的绑定")
    function.body.pop(0)
    if reuse:
        fallback = function.body[0].value
        if not isinstance(fallback, ast.Call) or not isinstance(fallback.func, ast.Attribute):
            raise ValueError("无法核对空补丁的原回退")
        tensor = function.args.args[0].arg
        name = fallback.func.attr
        expected = ast.parse(f"torch.nn.functional.{name}({tensor})", mode="eval")
        if name.startswith("_") or ast.dump(fallback) != ast.dump(expected.body):
            raise ValueError("空补丁只能直接回退到原单输入函数")
    elif ast.dump(module) != ast.dump(_module(before)):
        raise ValueError("守卫之外还有变更或原回退已改变")


def _check_upstream(lab, engine, sub, target):
    flag = sub["flag"]
    entries = [item for item in catalog.read("upstream") if flag in item["flags"]]
    if len(entries) != 1 or entries[0]["target"] != sub["target"] or entries[0]["flags"] != [flag]:
        raise ValueError("空补丁需唯一已登记的守卫，别名或跨目标激活不能自动启用")
    paths = lab.git(engine, "grep", "-l", "-F", flag, "HEAD", "--", "vllm_ascend").decode()
    if sorted(paths.splitlines()) != sorted(["HEAD:" + _CONFIG, "HEAD:" + str(target)]):
        raise ValueError("已登记开关还有其他源码引用")


def _source(lab, sub, plan):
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
    reuse = sub["action"] == "reuse"
    expected = [] if reuse else [str(target), _CONFIG]
    if sorted(changed) != sorted(expected) or target.suffix != ".py":
        raise ValueError("无法证明所有变更均受已核对的守卫约束")
    for file in [engine / target, engine / _CONFIG]:
        if file.resolve() != file or not file.is_file() or not file.is_relative_to(engine):
            raise ValueError("守卫源码不存在或使用符号链接")
    patch = lab.git(engine, "diff", "--binary", "HEAD")
    if (
        hashlib.sha256(patch).hexdigest() != sub["patch_sha256"]
        or lab.git(engine, "ls-files", "--others", "--exclude-standard").strip()
    ):
        raise ValueError("守卫源码已偏离独立复验补丁")
    return engine, target, reuse


def check_selector(lab: ModuleType, sub: dict, plan: dict, layout: dict | None) -> str:
    """Bind the complete selector and config to the formal checkout without loading its code."""
    engine, target, reuse = _source(lab, sub, plan)
    flag = sub["flag"]
    if not re.fullmatch(r"qwen35_[a-zA-Z0-9_]+", flag):
        raise ValueError("守卫仅支持已登记的配置开关")
    before = lab.git(engine, "show", "HEAD:" + _CONFIG)
    config = (engine / _CONFIG).read_bytes()
    data = (engine / target).read_bytes()
    if reuse:
        parent = lab.git(engine, "show", "HEAD:" + str(target))
        _check_upstream(lab, engine, sub, target)
        if before != config or parent != data:
            raise ValueError("空补丁实际源码与已登记版本不一致")
    _check_config(before, config, flag, reuse)
    if layout is None:
        raise ValueError("缺少逐步实测布局，无法比对守卫")
    if not reuse and len(layout["shape"]) == 1 and layout["stride"] == [1]:
        _selector(data, flag, layout["shape"][0])
    else:
        original = data if reuse else lab.git(engine, "show", "HEAD:" + str(target))
        _tensor_selector(original, data, flag, layout, reuse)
    return hashlib.sha256(data).hexdigest()
