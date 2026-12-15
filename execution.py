"""Small, optional provenance attached to the existing per-contributor identity."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OPTIONS = ("model_revision", "harness_version", "reasoning_effort", "prompt_sha256", "tools_sha256")
REPORTS = ("reported_model", "reported_revision", "reported_effort")
GROUPS = ("model_harness", "model", "agent_instance")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def skill(name, files, required):
    """The order, reference paths and exact bytes are part of the version."""
    parts = [{"path": path, "sha256": sha(text)} for path, text in files.items()]
    return dict(name=name, files=parts, required=required, status="declared",
                sha256=sha(json.dumps(parts, sort_keys=True)))


def declared_skills(paths):
    if not paths:
        return []
    base = ROOT / ".agents/skills"
    groups = {"ascend-inference-loop": {}}
    for item in paths:
        path = Path(item)
        if (path.is_absolute() or ".." in path.parts or len(path.parts) < 2
                or path.suffix != ".md" or not (base / path).resolve().is_relative_to(base.resolve())):
            raise ValueError(f"无效 Skill 相对路径 {item}")
        groups.setdefault(path.parts[0], {})[path.as_posix()] = None
    result = []
    for name, refs in groups.items():
        paths = dict.fromkeys([f"{name}/SKILL.md", *sorted(refs)])
        files = {p: (base / p).read_bytes().decode() for p in paths}
        result.append(skill(name, files, name == "ascend-inference-loop"))
    return result


def snapshot(cfg):
    for key in ("prompt_sha256", "tools_sha256"):
        value = cfg.get(key)
        if value and (len(value) != 64 or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError(f"无效摘要 {key}")
    return {
        "schema_version": 1,
        **{key: cfg.get(key) or None for key in OPTIONS},
        "workspace": cfg.get("workspace") or cfg.get("local_parent") or None,
        "reported": {key.removeprefix("reported_"): cfg.get(key) or None for key in REPORTS},
        "skills": declared_skills(cfg.get("skill_files")),
    }


def group(ident, by):
    stack = ident["identity_key"]
    if by == "model" and ident.get("model_name"):
        return "/".join(filter(None, (ident.get("model_provider"), ident["model_name"])))
    if by == "agent_instance":
        return f'{ident["node_id"]}/{ident["agent_id"]}:{stack}'
    return stack
