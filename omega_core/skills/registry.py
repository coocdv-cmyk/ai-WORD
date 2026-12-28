"""Permanent skill modules: verified programs persisted and re-executed in the sandbox."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from ..reasoning.sandbox import Sandbox, static_check
from ..utils import atomic_write_text, load_json, safe_name, save_json, utc_now


class SkillRegistry:
    def __init__(self, root: str | Path, sandbox: Sandbox | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.sandbox = sandbox or Sandbox()
        data = load_json(self.index_path, {"format": "omega-skill-index", "version": 1, "skills": {}})
        if not isinstance(data, dict) or not isinstance(data.get("skills"), dict):
            data = {"format": "omega-skill-index", "version": 1, "skills": {}}
        self.index: dict[str, Any] = data
        self._save_index()

    def _save_index(self) -> None:
        save_json(self.index_path, self.index, indent=2)

    def list(self) -> list[dict[str, Any]]:
        return sorted(self.index["skills"].values(), key=lambda r: r["name"])

    def get(self, name: str) -> dict[str, Any] | None:
        return self.index["skills"].get(name)

    def install(self, name: str, code: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        name = safe_name(name, "skill")
        if not name.isidentifier():
            raise ValueError(f"skill name must be a valid Python identifier: {name!r}")
        errors = static_check(code)
        if errors:
            raise ValueError("skill code rejected by sandbox policy: " + "; ".join(errors))
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            raise ValueError(f"invalid skill code: {exc}") from exc
        if not any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body):
            raise ValueError(f"skill code must define top-level function '{name}'")
        existing = self.get(name)
        version = int(existing["version"]) + 1 if existing else 1
        skill_dir = self.root / name
        skill_dir.mkdir(parents=True, exist_ok=True)
        created = existing.get("created", utc_now()) if existing else utc_now()
        record = {
            "name": name,
            "version": version,
            "description": str((metadata or {}).get("description", "")),
            "signature": str((metadata or {}).get("signature", f"{name}(...)")),
            "kind": str((metadata or {}).get("kind", "synthesized_program")),
            "verified": True,
            "source": str((metadata or {}).get("source", "first_principles_engine")),
            "created": created,
            "updated": utc_now(),
            "uses": int(existing.get("uses", 0)) if existing else 0,
            "complexity": (metadata or {}).get("complexity"),
            "checks": (metadata or {}).get("checks", []),
            "properties": (metadata or {}).get("properties", []),
            "task": (metadata or {}).get("task"),
            "verification": (metadata or {}).get("verification"),
            "file": f"{name}/skill.py",
        }
        atomic_write_text(skill_dir / "skill.py", code)
        save_json(skill_dir / "skill.json", record, indent=2)
        self.index["skills"][name] = record
        self._save_index()
        return record

    def load_code(self, name: str) -> str | None:
        record = self.get(name)
        if not record:
            return None
        path = self.root / name / "skill.py"
        if not path.exists():
            return None
        return path.read_text(encoding="utf-8")

    def run(self, name: str, args: list[Any], timeout: float = 5.0) -> dict[str, Any]:
        code = self.load_code(name)
        if code is None:
            return {"ok": False, "error": f"skill not found: {name}"}
        rep = self.sandbox.run(code, name, [{"id": 0, "args": args}], timeout=timeout, repeat=1, check_mutation=False)
        if not rep["ok"] or not rep["results"]:
            return {
                "ok": False,
                "error": rep.get("setup_error") or rep.get("worker_error") or "; ".join(rep.get("static_errors") or []) or "execution failed",
            }
        result = rep["results"][0]
        record = self.index["skills"].get(name)
        if record is not None:
            record["uses"] = int(record.get("uses", 0)) + 1
            record["last_used"] = utc_now()
            self._save_index()
        if not result["ok"]:
            return {"ok": False, "error": result.get("error"), "error_type": result.get("error_type")}
        return {"ok": True, "value": result.get("value"), "skill": name}

    def stats(self) -> dict[str, Any]:
        items = self.index["skills"]
        return {
            "skills": len(items),
            "total_uses": sum(int(r.get("uses", 0)) for r in items.values()),
            "names": sorted(items.keys()),
        }
