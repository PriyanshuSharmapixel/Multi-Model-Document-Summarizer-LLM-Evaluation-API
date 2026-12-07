"""Versioned YAML prompt registry for reproducible prompt engineering."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml

from app.schemas.models import PromptTemplateInfo


class PromptNotFoundError(KeyError):
    """Raised when a requested task/version prompt template does not exist."""


class PromptRegistry:
    """Loads and renders versioned prompt templates from disk."""

    def __init__(self, prompts_dir: Path | str) -> None:
        self.prompts_dir = Path(prompts_dir)
        self._templates: dict[tuple[str, str], PromptTemplateInfo] = {}
        self.reload()

    def reload(self) -> None:
        """Scan `prompts_dir` and load all `*.yaml` / `*.yml` templates."""
        self._templates.clear()
        if not self.prompts_dir.exists():
            return

        for path in sorted(self.prompts_dir.glob("*.y*ml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            info = PromptTemplateInfo(**data)
            self._templates[(info.task, info.version)] = info

    def list_prompts(self, task: str | None = None) -> list[PromptTemplateInfo]:
        """List all registered prompt templates, optionally filtered by task."""
        items = list(self._templates.values())
        if task:
            items = [item for item in items if item.task == task]
        return sorted(items, key=lambda p: (p.task, p.version))

    def get(self, task: str, version: str) -> PromptTemplateInfo:
        """Fetch a specific prompt template by task and version."""
        key = (task, version)
        if key not in self._templates:
            available = [f"{t}:{v}" for t, v in sorted(self._templates.keys())]
            raise PromptNotFoundError(
                f"Prompt '{task}:{version}' not found. Available: {available}"
            )
        return self._templates[key]

    def render(self, task: str, version: str, **variables: Any) -> tuple[str, str]:
        """Render `(system_prompt, user_prompt)` for the given task and version."""
        template = self.get(task, version)
        user_prompt = template.user_template.format(**variables)
        return template.system_prompt.strip(), user_prompt.strip()
