"""Read the official R11 launch receipts without importing vLLM or touching NPUs."""

import json
from configparser import ConfigParser
from configparser import Error as ConfigError
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from rsi_lab.core.workload import canonical_sha256
from rsi_lab.paths import ROOT
from rsi_lab.runs import digest

RELEASE = "full-answer-b1-20261126-r11"
GATE = "org.vllm-hust.rsi-r11-gate"
PLUGIN = "rsi_r11_gate"
FLAG = "VLLM_HUST_RSI_GATE"


def _read(path):
    return json.loads(path.read_bytes())


def wheel_info(wheel, installed):
    """Only standalone Manifest 0.3 Python entry points with one opt-in flag."""
    with ZipFile(wheel) as archive:
        (descriptor,) = [
            n for n in archive.namelist() if n.endswith("/vllm-hust-extension-v0.3.json")
        ]
        package = descriptor.split("/")[0] + "/"
        manifest = json.loads(archive.read(descriptor))
        activation = manifest["activation"]
        if (
            manifest["schema_version"] != "0.3"
            or manifest["kind"] != "in_process_plugin"
            or manifest.get("requires_services")
            or manifest.get("requires_extensions")
            or activation.get("additional_config")
        ):
            raise ValueError("仅支持无外部依赖的 Manifest 0.3 独立插件")
        (entry,) = activation["entry_points"]
        ((flag, value),) = activation["environment"].items()
        (metadata,) = [n for n in archive.namelist() if n.endswith(".dist-info/entry_points.txt")]
        entries = ConfigParser(interpolation=None)
        entries.optionxform = str
        entries.read_string(archive.read(metadata).decode())
        (carrier,) = manifest["implementation"]
        plugin = entry["name"]
        if (
            entry["group"] != "vllm.general_plugins"
            or carrier["name"] != plugin
            or entries[entry["group"]][plugin] != carrier["value"]
            or entries["vllm_hust.extension_bundles"][manifest["extension_id"]] != package[:-1]
            or not flag.startswith("VLLM_HUST_")
            or value != "1"
        ):
            raise ValueError("插件入口或开关不匹配")
        names = set(archive.namelist())
        if any(
            path.relative_to(installed).as_posix() not in names
            for path in installed.rglob("*")
            if path.suffix in {".py", ".so", ".pth"} or path.name == "entry_points.txt"
        ):
            raise ValueError("请使用只安装该 Wheel 的干净插件目录")
        for name in names:
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("非法 Wheel 路径")
            if not name.endswith(("/", ".dist-info/RECORD")) and (
                installed / name
            ).read_bytes() != archive.read(name):
                raise ValueError(f"安装内容与 Wheel 不一致: {name}")
        if package + "__init__.py" not in names or (
            plugin == PLUGIN and package + "kernel.py" not in names
        ):
            raise ValueError("Wheel 缺少实现")
        source = {
            name: digest(installed / name)
            for name in names
            if name.startswith(package) and name.endswith(".py")
        }
    info = dict(
        id=manifest["extension_id"],
        version=manifest["extension_version"],
        wheel_sha256=digest(wheel),
        source_sha256=canonical_sha256(source),
    )
    return info, plugin, flag, manifest


def gate_identity(wheel, installed):
    info, plugin, flag, _ = wheel_info(wheel, installed)
    if (info["id"], info["version"], plugin, flag) != (GATE, "0.1.0", PLUGIN, FLAG):
        raise ValueError("不支持的门控 MOD 或版本")
    return info


def claim_resources(resources, claims):
    # Same keys and modes as the R11 manager's reject_conflicting_plans.
    for claim in claims:
        key = claim["scope"], claim["resource"]
        mode = claim["mode"]
        if mode not in ("exclusive", "shared") or (
            key in resources and (mode == "exclusive" or resources[key] == "exclusive")
        ):
            raise ValueError(f"资源冲突或未知模式 {key}")
        resources[key] = mode


OFFICIAL = [
    "ascend",
    "ascend_model",
    "ascend_model_loader",
    "ascend_kv_connector",
    "kv_materialization",
    "hust_microflow_school028_fa",
    "hust_joint_packed",
    "hust_joint_packed",
    "hust_state_page_copy",
]


def plugins_for(config):
    """Validate the same isolated wheels before launch and on replay."""
    from packaging.specifiers import SpecifierSet

    if bool(config.get("wheel")) != bool(config.get("plugin")):
        raise ValueError("需要配套的 Wheel 和安装目录")
    items = list(config.get("verified", []))
    if config.get("wheel"):
        items.append(config)
    if not items:
        return [], None
    sdk = Path(config["installation"]) / "sdk"
    resources = {}
    for path in (sdk / "mods").glob("*/*/vllm-hust-extension-v0.3.json"):
        claim_resources(resources, _read(path).get("resource_claims", []))
    stack = []
    for item in items:
        wheel, installed = Path(item["wheel"]), Path(item["plugin"])
        info, plugin, flag, manifest = wheel_info(wheel, installed)
        if info["id"] == GATE or plugin == PLUGIN or flag == FLAG:
            gate_identity(wheel, installed)
        host = _read(sdk.parent / "installation.json")["dependencies"]["metadata"]["vllm"]
        if (
            manifest["host"]["provider"] != "vllm"
            or manifest["host"]["name"] != "vllm"
            or not SpecifierSet(manifest["host"]["version_range"]).contains(host, prereleases=True)
        ):
            raise ValueError("MOD 与当前宿主不兼容")
        if (
            plugin in OFFICIAL
            or plugin == "hust_m01_correction"
            or flag in {"VLLM_HUST_EXT_CONFIG", "VLLM_HUST_PHYSICAL_DEVICES"}
            or any(
                m["plugin"] == plugin or m["flag"] == flag or m["id"] == info["id"] for m in stack
            )
        ):
            raise ValueError("重复插件、开关或资源冲突")
        claim_resources(resources, manifest["resource_claims"])
        stack.append(dict(info, plugin=plugin, flag=flag))
    candidate = stack.pop() if config.get("wheel") else None
    return stack, candidate


def stable_env(env):
    # Ignore only the per-launch IPC socket, receipts and empty cache locations.
    ephemeral = {
        "ASCEND_PROCESS_LOG_PATH",
        "ASCEND_CACHE_PATH",
        "VLLM_RPC_BASE_PATH",
        "HUST_MICROFLOW_CACHE_ROOT",
        "VLLM_CACHE_ROOT",
        "HUST_MOD_EVENT_DIR",
        "HUST_MICROFLOW_EVENT_DIR",
        "VLLM_HUST_TEST_OUTPUT",
        "VLLM_KV_MATERIALIZATION_LOG_PATH",
        "VLLM_KV_MATERIALIZATION_RUNTIME_EVENT_LOG_PATH",
    }
    return {k: v for k, v in env.items() if k not in ephemeral}


def profiler_config(folder):
    return dict(
        profiler="torch",
        torch_profiler_dir=str(folder) + "-traces",
        torch_profiler_with_stack=False,
        torch_profiler_with_memory=False,
        ignore_frontend=True,
    )


def identity(folder, *, config=None, capture_port=None):
    """One dry-run directory per workspace. A legacy checkout never supplies R11 identity."""
    try:
        if config is None:
            config = _read(folder / "r11.json")
        sdk = Path(config["installation"]) / "sdk"
        receipt = _read(sdk.parent / "installation.json")
        plan = _read(folder / "launch-command.json")
        env = _read(folder / "runtime-environment.json")
        cmd = plan["command"]
        if capture_port is not None:
            if cmd[-2] != "--profiler-config" or cmd.count("--profiler-config") != 1:
                raise ValueError("缺少唯一的 R11 Profiling 配置")
            profiler = json.loads(cmd[-1])
            if profiler != profiler_config(folder):
                raise ValueError("Profiling 配置或轨迹路径不一致")
            del cmd[-2:]
            cmd[cmd.index("--port") + 1] = capture_port
            env.pop("VLLMHUST_ENGINE_LOCKS", None)
        if (
            receipt["package_version"] != "2026.11.26.11"
            or receipt["release"] != RELEASE
            or plan["release"] != RELEASE
            or cmd[:3]
            != [receipt["python"], str(sdk / "mods/correction/corrected_service_entry.py"), "serve"]
            or plan["runtime_geometry"]["config"]["id"] != "r10-3072-E36-R54"
            or env["MTP_TOKENS"] != "2"
            or cmd[cmd.index("--worker-cls") + 1] != "betterscale.qwen35_worker.Worker"
        ):
            raise ValueError("不是官方 R11 Qwen3.5 TP2 启动计划")
        graph = json.loads(cmd[cmd.index("--compilation-config") + 1])
        mtp = json.loads(cmd[cmd.index("--speculative-config") + 1])
        if (
            cmd[cmd.index("--tensor-parallel-size") + 1] != "2"
            or graph["cudagraph_mode"] != "FULL"
            or mtp["method"] != "mtp"
            or mtp["num_speculative_tokens"] != 2
        ):
            raise ValueError("需要 TP2、FULL、MTP2")
        manager = sdk / "config/manager.json"
        if env["VLLM_HUST_EXT_CONFIG"] != str(manager) or digest(manager) != (
            "ec8634dd52dad7a67573c272610c93583ca50475f7b3bcae19fb67cd1b62c164"
        ):
            raise ValueError("官方 Manager 配置已改变")
        plugins = env["VLLM_PLUGINS"].split(",")
        official = OFFICIAL.copy()
        stack, candidate = plugins_for(config)
        plugin = candidate["plugin"] if candidate else PLUGIN
        flag = candidate["flag"] if candidate else FLAG
        official[-2:-2] = [item["plugin"] for item in stack]
        if any(
            env.get(m["flag"]) != "1" or env.get(m["flag"] + "_KILL", "0") != "0" for m in stack
        ):
            raise ValueError("已验证 MOD 开关不一致")
        if candidate:
            official.insert(-2, plugin)
        if plugins != official:
            raise ValueError("R11 官方插件顺序或组成不匹配")
        if candidate and (env.get(flag) not in ("0", "1") or env.get(flag + "_KILL", "0") != "0"):
            raise ValueError("候选开关缺失或冲突")
        if not candidate and env.get(FLAG) == "1" and not any(m["flag"] == FLAG for m in stack):
            raise ValueError("插件缺包或开关冲突")
        mod = candidate
        if mod and mod["id"] == GATE:
            mod = {k: v for k, v in mod.items() if k not in ("flag", "plugin")}
        # R11 exports the same packed-host name twice. The Manager removes the
        # duplicate and the corrected child replaces the original school plugin.
        effective = list(dict.fromkeys(plugins))
        effective[effective.index("hust_microflow_school028_fa")] = "hust_m01_correction"
        return dict(
            **({"verified": stack} if stack else {}),
            release=RELEASE,
            base_sha256=digest(sdk / "provenance/installed-files.json"),
            manager_sha256=digest(manager),
            plan_sha256=canonical_sha256(plan),
            environment_sha256=canonical_sha256(stable_env(env)),
            plugins=effective,
            mod=mod,
            enabled=bool(candidate and env.get(flag) == "1"),
        )
    except (OSError, ConfigError, KeyError, IndexError, TypeError, BadZipFile, ValueError) as exc:
        raise ValueError(f"R11 工作区校验失败: {exc}") from exc


def component_evidence(runtime):
    """This sample is component evidence only, never a fixed-profile capture."""
    path = ROOT / "examples/r11_gate/evidence.json"
    if runtime["mod"] and path.is_file():
        arm = "enabled" if runtime["enabled"] else "disabled"
        if _read(path).get(arm) == runtime:
            return str(path.relative_to(ROOT))
    return None
