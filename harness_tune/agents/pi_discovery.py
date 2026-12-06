"""Host environment, Pi bundle, and isolated container config discovery helpers."""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from harness_tune.core.manifest import ModelProfile

logger = logging.getLogger(__name__)

SAFE_COMPAT_KEYS = {
    "supportsStore",
    "supportsDeveloperRole",
    "supportsReasoningEffort",
    "supportsUsageInStreaming",
    "supportsFinishReason",
    "maxTokensField",
    "thinkingFormat",
    "reasoningEffortMap",
}


def get_enhanced_env() -> Dict[str, str]:
    """Return process environment with user local bin and nvm Node paths prepended."""
    env = os.environ.copy()
    user_home = Path.home()
    extra_paths = [
        str(user_home / ".local" / "bin"),
        str(user_home / "bin"),
    ]
    nvm_node_dir = user_home / ".nvm" / "versions" / "node"
    if nvm_node_dir.exists():
        for version_dir in sorted(nvm_node_dir.iterdir(), reverse=True):
            bin_dir = version_dir / "bin"
            if bin_dir.exists():
                extra_paths.append(str(bin_dir))
                break
    current_path = env.get("PATH", "")
    env["PATH"] = ":".join(extra_paths) + (":" + current_path if current_path else "")
    return env


def resolve_host_pi_bundle() -> Tuple[Path, Path]:
    """Locate host Node binary and managed Pi Coding Agent release directory."""
    user_home = Path.home()
    node_candidates: List[Path] = [
        user_home / ".local" / "share" / "pi-node" / "current" / "bin" / "node",
    ]
    nvm_dir = user_home / ".nvm" / "versions" / "node"
    if nvm_dir.exists():
        for vdir in sorted(nvm_dir.iterdir(), reverse=True):
            node_candidates.append(vdir / "bin" / "node")

    which_node = shutil.which("node")
    if which_node:
        node_candidates.append(Path(which_node))

    node_bin: Optional[Path] = None
    for cand in node_candidates:
        if cand.exists() and cand.is_file():
            node_bin = cand.resolve()
            break
    if node_bin is None:
        raise FileNotFoundError("Host Node.js binary not found for Pi container bundle.")

    install_root = user_home / ".pi" / "agent" / "install"
    current_file = install_root / "current-version"
    release_dir: Optional[Path] = None
    if current_file.exists():
        version = current_file.read_text(encoding="utf-8").strip()
        cand_rel = install_root / "releases" / version
        if (cand_rel / "node_modules" / "@earendil-works" / "pi-coding-agent" / "dist" / "bundle" / "cli.js").exists():
            release_dir = cand_rel.resolve()

    if release_dir is None and (install_root / "releases").exists():
        for rdir in sorted((install_root / "releases").iterdir(), reverse=True):
            if (rdir / "node_modules" / "@earendil-works" / "pi-coding-agent" / "dist" / "bundle" / "cli.js").exists():
                release_dir = rdir.resolve()
                break

    if release_dir is None:
        raise FileNotFoundError(
            f"Managed Pi release directory not found under {install_root / 'releases'}."
        )
    return node_bin, release_dir


def resolve_user_profile_paths(
    user_skills_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Resolve non-secret personal Pi profile paths (packages, git, npm, skills)."""
    user_home = Path.home()
    pi_agent_dir = user_home / ".pi" / "agent"

    git_dir = pi_agent_dir / "git"
    npm_dir = pi_agent_dir / "npm"
    skills_cand = (
        Path(user_skills_dir).expanduser().resolve()
        if user_skills_dir
        else (user_home / ".agents" / "skills")
    )

    packages: List[str] = []
    settings_path = pi_agent_dir / "settings.json"
    if settings_path.exists():
        try:
            raw_settings = json.loads(settings_path.read_text(encoding="utf-8"))
            raw_pkgs = raw_settings.get("packages", [])
            if isinstance(raw_pkgs, list):
                packages = [str(p) for p in raw_pkgs if isinstance(p, str) and p.strip()]
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Failed to read Pi settings packages from %s: %s", settings_path, exc)
            packages = []

    return {
        "git_dir": git_dir.resolve() if git_dir.exists() else None,
        "npm_dir": npm_dir.resolve() if npm_dir.exists() else None,
        "skills_dir": skills_cand.resolve() if skills_cand.exists() else None,
        "packages": packages,
    }


def resolve_provider_compat(provider_name: str) -> Optional[Dict[str, Any]]:
    """Read non-secret provider compat flags (e.g. thinkingFormat) from ~/.pi/agent/models.json."""
    if not provider_name or provider_name == "unknown":
        return None
    models_path = Path.home() / ".pi" / "agent" / "models.json"
    if not models_path.exists():
        return None
    try:
        data = json.loads(models_path.read_text(encoding="utf-8"))
        prov_cfg = data.get("providers", {}).get(provider_name, {})
        compat = prov_cfg.get("compat")
        if not isinstance(compat, dict):
            return None
        filtered = {k: v for k, v in compat.items() if k in SAFE_COMPAT_KEYS}
        return filtered or None
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Failed to read provider compat from %s: %s", models_path, exc)
        return None


def write_isolated_container_models_json(
    target_dir: Path,
    base_url: str,
    model_profile: ModelProfile,
    packages: Optional[List[str]] = None,
    compat: Optional[Dict[str, Any]] = None,
    *,
    api: str = "openai-completions",
    modalities: tuple[str, ...] = ("text",),
) -> None:
    """Write a secret-free models.json and settings.json into target_dir for isolated container runs."""
    target_dir.mkdir(parents=True, exist_ok=True)
    provider_name = model_profile.provider if model_profile.provider not in ("", "unknown") else "local"
    provider_entry: Dict[str, Any] = {
        "baseUrl": base_url,
        "api": api,
        "apiKey": "local-unused",
        "models": [
            {
                "id": model_profile.model_name,
                "name": model_profile.model_name,
                "contextWindow": model_profile.context_window,
                "maxTokens": 16384,
                "reasoning": True,
                "input": list(modalities),
            }
        ],
    }
    if compat and api == "openai-completions":
        provider_entry["compat"] = dict(compat)

    models_payload = {"providers": {provider_name: provider_entry}}
    (target_dir / "models.json").write_text(
        json.dumps(models_payload, indent=2), encoding="utf-8"
    )
    settings_payload: Dict[str, Any] = {
        "defaultProvider": provider_name,
        "defaultModel": model_profile.model_name,
        "defaultThinkingLevel": model_profile.thinking_level or "medium",
    }
    if packages:
        settings_payload["packages"] = list(packages)
    (target_dir / "settings.json").write_text(
        json.dumps(settings_payload, indent=2), encoding="utf-8"
    )
