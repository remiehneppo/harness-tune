"""Evaluation-only snapshot and runtime checks for the active local Pi profile."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from harness_tune.agents.base import CandidateEvaluationError
from harness_tune.agents.pi_agent import PiCodingAgent, PiProcessError
from harness_tune.core.manifest import HarnessManifest
from harness_tune.core.trace import ExecutionTrace

PROBE = Path(__file__).with_name("pi_daily_probe.mjs")
EDITABLE = {"system_prompt", "tool_policy", "skills"}
PRIVATE_NAMES = {
    ".git", ".env", ".npmrc", ".netrc", ".ssh", ".aws", ".gnupg", "auth.json", "trust.json", "sessions",
    "models-store.json", "mcp.json", "credentials", "secrets", "auth", "billing", "sandbox",
}
RESOURCE_NAMES = (
    "SYSTEM.md", "APPEND_SYSTEM.md", "AGENTS.md", "CLAUDE.md", "extensions",
    "skills", "prompts", "themes", "git", "npm", "bin",
)


def tree_identity(root: Path) -> dict:
    """Hash file contents, link targets and executable bits."""
    paths = sorted(root.rglob("*")) if root.is_dir() else [root]
    result = {}
    for path in paths:
        key = str(path.relative_to(root))
        if path.is_symlink():
            result[key] = ["link", os.readlink(path)]
        elif path.is_file():
            with path.open("rb") as stream:
                hasher = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(chunk)
                digest = hasher.hexdigest()
            result[key] = [digest, path.stat().st_mode & 0o111]
        elif path.is_dir():
            result[key] = ["dir"]
    return result


def _ignored(_directory, names):
    return {name for name in names if name in PRIVATE_NAMES or name.startswith(".env.")}


def _copy_resource(source: Path, destination: Path, *, runtime=False) -> None:
    if source.is_symlink():
        raise ValueError(f"Daily Pi resource root must be a regular file or directory: {source}")
    if source.is_dir():
        shutil.copytree(source, destination, symlinks=True, ignore=None if runtime else _ignored)
    elif source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


class DailyProfileParityError(ValueError):
    """The source profile contains configuration the snapshot cannot preserve."""


def _require_supported_fields(data, retained, excluded, *, scope):
    unsupported = sorted(set(data) - retained - excluded)
    if unsupported:
        raise DailyProfileParityError(
            f"Daily Pi baseline is not equivalent. Unsupported {scope} fields: {', '.join(unsupported)}."
        )


def _read_daily_settings(source: Path) -> tuple[dict, dict]:
    settings = json.loads((source / "settings.json").read_text())
    models = json.loads((source / "models.json").read_text())
    provider, model, thinking = (
        settings.get(key) for key in ("defaultProvider", "defaultModel", "defaultThinkingLevel")
    )
    if not all(isinstance(value, str) and value for value in (provider, model, thinking)):
        raise ValueError("Daily Pi requires a provider, model and thinking level in settings.json.")
    config = models.get("providers", {}).get(provider, {})
    endpoint = urlsplit(config.get("baseUrl", ""))
    try:
        local = endpoint.hostname == "localhost" or ipaddress.ip_address(endpoint.hostname).is_loopback
    except ValueError:
        local = False
    if (not local or endpoint.scheme not in {"http", "https"} or endpoint.username or
            endpoint.password or endpoint.query or endpoint.fragment):
        raise ValueError("Daily Pi requires a credential-free loopback model URL in models.json.")
    entries = [item for item in config.get("models", []) if item.get("id") == model]
    if len(entries) != 1:
        raise ValueError(f"Daily Pi model {provider}/{model} is missing or ambiguous in models.json.")
    model_fields = {
        "id", "name", "api", "reasoning", "thinkingLevelMap", "input", "cost",
        "contextWindow", "maxTokens", "compat",
    }
    provider_fields = {"baseUrl", "api", "compat", "name"}
    _require_supported_fields(config, provider_fields, {"models", "apiKey"}, scope="provider")
    _require_supported_fields(entries[0], model_fields, set(), scope="selected model")
    sanitized = {key: config[key] for key in provider_fields if key in config}
    sanitized["models"] = entries
    # Preserve literal placeholders. Copying a real credential, or substituting
    # a different auth value for one, would violate the daily parity contract.
    if "apiKey" in config:
        if config["apiKey"] not in ("local-unused", "local", "none", "dummy", "ollama"):
            raise DailyProfileParityError(
                "Daily Pi baseline is not equivalent. The local provider uses an unsupported apiKey."
            )
        sanitized["apiKey"] = config["apiKey"]
    settings_fields = {
        "defaultProvider", "defaultModel", "defaultThinkingLevel", "packages",
        "extensions", "skills", "prompts", "themes", "enableSkillCommands",
        "defaultTools", "enabledBuiltInExtensions", "disabledBuiltInExtensions",
        "quietStartup", "hideThinkingBlock", "shellPath", "codemode",
        "compaction", "retry", "transport", "thinkingBudgets",
    }
    _require_supported_fields(
        settings, settings_fields, {"$schema", "lastChangelogVersion"}, scope="settings",
    )
    return (
        {key: value for key, value in settings.items() if key in settings_fields},
        {"providers": {provider: sanitized}},
    )


def load_mcp_selection(path: Path | None) -> tuple[dict, list[str]]:
    """Build a Pi MCP configuration from explicit read-only HTTP servers."""
    payload = json.loads(path.read_text()) if path else {"servers": {}}
    if not isinstance(payload, dict) or set(payload) != {"servers"} or not isinstance(payload["servers"], dict):
        raise ValueError("Daily MCP configuration requires a servers object.")
    servers = {}
    expected = []
    for name, selection in payload["servers"].items():
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not isinstance(selection, dict)
                or set(selection) != {"url", "read_only", "tools"} or selection["read_only"] is not True):
            raise ValueError(f"Daily MCP server {name!r} requires url, read_only=true and tools.")
        if not isinstance(selection["url"], str):
            raise ValueError(f"Invalid Daily MCP URL for {name}.")
        url = urlsplit(selection["url"])
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username or
                url.password or url.query or url.fragment):
            raise ValueError(f"Daily MCP server {name} requires a credential-free HTTP URL.")
        tools = selection["tools"]
        if (not isinstance(tools, list) or not tools or
                any(not isinstance(tool, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", tool)
                    for tool in tools)):
            raise ValueError(f"Daily MCP server {name} requires exact tool names.")
        servers[name] = {
            "url": selection["url"], "exposure": "hidden",
            "toolExposure": {tool: "direct" for tool in tools},
        }
        expected.extend(
            f"mcp__{name.replace('-', '_')}__{re.sub(r'[^A-Za-z0-9_]', '_', tool)}"
            for tool in tools
        )
    if len(expected) != len(set(expected)) or len(servers) != len({n.replace("-", "_") for n in servers}):
        raise ValueError("Daily MCP server or tool names collide after Pi normalization.")
    return {"autoEnableCodemode": False, "mcpServers": servers}, sorted(expected)


class DailyPiAgent(PiCodingAgent):
    """Run the installed Pi against frozen, read-only evaluation inputs."""

    def __init__(self, manifest: HarnessManifest, root: Path, mcp_path: Path | None = None):
        self.root = root
        self.home = Path.home()
        self.source = Path(os.environ.get("PI_CODING_AGENT_DIR", self.home / ".pi/agent")).resolve()
        env = self._get_enhanced_env()
        executable = shutil.which("pi", path=env["PATH"])
        self.bwrap = shutil.which("bwrap")
        if not executable or not self.bwrap:
            raise ValueError("Daily Pi requires pi and bubblewrap on PATH.")
        self.launcher = Path(executable).resolve()
        self.version = subprocess.check_output([executable, "--version"], env=env, text=True, timeout=15).strip()
        settings, models = _read_daily_settings(self.source)
        self._source_config = (settings, models)
        profile = manifest.model_profile
        profile.provider = settings["defaultProvider"]
        profile.model_name = settings["defaultModel"]
        profile.thinking_level = settings["defaultThinkingLevel"]
        super().__init__(pi_executable=executable, mode="real", provider=profile.provider,
                         thinking_level=profile.thinking_level)
        self.model = profile.to_dict()
        self.mcp, self.mcp_names = load_mcp_selection(mcp_path)
        self.profile = root / "profile"
        self.profile.mkdir()
        for name, content in (("settings.json", settings), ("models.json", models), ("mcp.json", self.mcp)):
            (self.profile / name).write_text(json.dumps(content), encoding="utf-8")

        self.resources = {}
        self.source_masks = {}
        self.empty_directory = root / "empty-directory"
        self.empty_directory.mkdir()
        self.empty_file = root / "empty-file"
        self.empty_file.touch()
        for name in RESOURCE_NAMES:
            self._snapshot_resource(self.source / name, self.profile / name)
        self._snapshot_resource(self.home / ".agents/skills", root / "global-skills")
        self._snapshot_settings_resources(settings)
        self._check_resource_links()
        self.install = self._snapshot_install(env)
        self._snapshot_resource(PROBE, root / "probe.mjs", "/evaluation/pi_daily_probe.mjs")
        self._baseline = manifest.evaluation_identity()
        self._prompt = self._read_prompt(manifest)
        self._tools = self._read_tools(manifest)
        self._skill_entries = manifest.skill_entries()
        self._skills = self._skill_files(manifest)
        self._skill_targets = {}
        self.identity = {
            "version": self.version,
            "pi": str(self.launcher),
            "install": tree_identity(root / "runtime"),
            "profile": tree_identity(self.profile),
            "extra_resources": {
                target: tree_identity(copy) for target, (_, copy) in self.resources.items()
                if copy.is_relative_to(root / "extra") or copy == root / "global-skills"
            },
            "model": self.model,
            "mcp": self.mcp,
            "probe": tree_identity(root / "probe.mjs"),
        }

    def _snapshot_resource(self, source: Path, copy: Path, target: str | None = None) -> None:
        if source.exists():
            runtime = copy.is_relative_to(self.root / "runtime")
            _copy_resource(source, copy, runtime=runtime)
            destination = str(target or source)
            self.resources[destination] = (source, copy)
            if source.is_dir() and not runtime:
                masks = []
                for directory, dirs, files in os.walk(source):
                    ignored = _ignored(directory, dirs + files)
                    dirs[:] = [entry for entry in dirs if entry not in ignored]
                    for name in sorted(ignored):
                        path = Path(directory) / name
                        if not path.is_symlink():
                            masks.append((path.relative_to(source), path.is_dir()))
                        else:
                            raise ValueError(f"Sensitive Pi resource path is a symlink: {path}")
                self.source_masks[destination] = masks
            elif not runtime and target is None:
                self.source_masks[destination] = []

    def _snapshot_settings_resources(self, settings: dict) -> None:
        for field in ("packages", "extensions", "skills", "prompts", "themes"):
            for value in settings.get(field, []):
                entry = value.get("source") if isinstance(value, dict) else value
                if not isinstance(entry, str):
                    raise ValueError(f"Invalid Pi resource entry in settings.{field}.")
                path = entry.lstrip("+-")
                if field == "packages" and not path.startswith(("/", ".", "~")):
                    # Installed npm and git packages are discovered in the frozen agent directory.
                    continue
                if any(character in path for character in "*?[]"):
                    # Glob filters select files within the standard frozen discovery roots.
                    if path.startswith(("/", ".", "~")):
                        raise ValueError(f"Explicit Pi resource paths cannot use globs: {path}")
                    continue
                location = Path(path).expanduser()
                if not location.is_absolute():
                    location = self.source / location
                if ".." in location.parts or _ignored(None, location.parts):
                    raise ValueError(f"Pi resource targets a protected profile path: {location}")
                if any(location.is_relative_to(target) for target in self.resources):
                    continue
                if location == self.home or not location.is_relative_to(self.home):
                    raise ValueError(f"Pi resource is outside the supported profile paths: {location}")
                if not location.exists():
                    raise ValueError(f"Configured Pi resource is unavailable: {location}")
                copy = self.root / "extra" / str(len(self.resources))
                self._snapshot_resource(location, copy)

    def _check_resource_links(self) -> None:
        roots = [Path(target) for target in self.resources]
        for target, (original, snapshot) in self.resources.items():
            for path in snapshot.rglob("*") if snapshot.is_dir() else ():
                if not path.is_symlink():
                    continue
                source_link = original / path.relative_to(snapshot)
                resolved = source_link.resolve()
                if not any(resolved.is_relative_to(root) for root in roots) or _ignored(None, resolved.parts):
                    raise ValueError(f"Pi resource symlink is outside the frozen profile: {source_link}")

    def _snapshot_install(self, env: dict) -> Path:
        install = self.launcher.parent.parent / "install"
        current = install / "current-version"
        if current.is_file():
            release = current.read_text().strip()
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", release):
                raise ValueError("Invalid installed Pi release identifier.")
            package_root = install / "releases" / release
            for source, name in ((current, "current-version"), (package_root, "release")):
                self._snapshot_resource(source, self.root / "runtime" / name)
            package = package_root / "node_modules/@earendil-works/pi-coding-agent"
        else:
            package = next((parent for parent in self.launcher.parents if (parent / "dist/index.js").is_file()), None)
            if package is None:
                raise ValueError(f"Cannot locate the active Pi package beside {self.launcher}.")
            self._snapshot_resource(package, self.root / "runtime" / "package")
        self._snapshot_resource(self.launcher, self.root / "runtime" / "pi")
        managed_node = self.home / ".local/share/pi-node/current/bin/node"
        node = managed_node if current.is_file() and managed_node.is_file() else shutil.which("node", path=env["PATH"])
        if not node:
            raise ValueError("Daily Pi requires the Node runtime used by the installed Pi.")
        self._snapshot_resource(Path(node).resolve(), self.root / "runtime" / "node", "/evaluation/bin/node")
        dist = package / "dist"
        if not (dist / "index.js").is_file():
            raise ValueError(f"Cannot locate the active Pi runtime API beside {self.launcher}.")
        return dist

    def sandbox(self, workspace: Path, *, network: bool) -> list[str]:
        cmd = [self.bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
        if network:
            cmd += ["--share-net"]
        cmd += ["--ro-bind", "/usr", "/usr", "--proc", "/proc", "--dev", "/dev",
                "--tmpfs", "/tmp", "--tmpfs", "/dev/shm", "--bind", str(workspace), "/workspace",
                "--chdir", "/workspace"]
        for path in ("/bin", "/sbin", "/lib", "/lib64", "/lib32", "/libx32"):
            if Path(path).is_symlink():
                cmd += ["--symlink", os.readlink(path), path]
            elif Path(path).is_dir():
                cmd += ["--ro-bind", path, path]
        for path in ("/etc/ld.so.cache", "/etc/hosts", "/etc/resolv.conf", "/etc/nsswitch.conf",
                     "/etc/ssl/certs", "/etc/passwd", "/etc/group"):
            if Path(path).exists():
                cmd += ["--ro-bind", path, path]
        for key, value in {
            "HOME": str(self.home), "TMPDIR": "/tmp", "LANG": "C.UTF-8", "TZ": "UTC",
            "PATH": "/evaluation/bin:/usr/local/bin:/usr/bin:/bin",
            "XDG_CACHE_HOME": "/tmp/cache", "XDG_CONFIG_HOME": "/tmp/config",
            "XDG_DATA_HOME": "/tmp/data", "GIT_CONFIG_NOSYSTEM": "1",
        }.items():
            cmd += ["--setenv", key, value]
        return cmd

    def _command(self, workspace, instruction, *, source=False, selected=True, probe=False,
                 prompt_file=None, tools=None, overlays=None):
        cmd = self.sandbox(workspace, network=True)
        # Use identical in-sandbox paths so Pi can discover packages and assemble
        # the same prompt in the source and snapshot, including skill file paths.
        for target, (original, snapshot) in self.resources.items():
            live_resource = source and target in self.source_masks
            cmd += ["--ro-bind", str(original if live_resource else snapshot), target]
            if live_resource:
                for relative, is_directory in self.source_masks[target]:
                    empty = self.empty_directory if is_directory else self.empty_file
                    cmd += ["--ro-bind", str(empty), str(Path(target) / relative)]
        for name in ("settings.json", "models.json", "mcp.json"):
            cmd += ["--ro-bind", str(self.profile / name), str(self.source / name)]
        for target, copy in (overlays or {}).items():
            cmd += ["--ro-bind", str(copy), target]
        if prompt_file:
            cmd += ["--ro-bind", str(prompt_file), "/evaluation/candidate-append.md"]
        expected = self.mcp_names if selected else []
        for key, value in {
            "PI_CODING_AGENT_DIR": str(self.source),
            "DAILY_PROBE": "1" if probe else "0",
            "DAILY_MCP_TOOLS": json.dumps(expected),
            "DAILY_TOOL_SELECTION": json.dumps(None if tools is None else tools + expected),
            "DAILY_PI_MODEL": json.dumps([self.provider, self.model["model_name"], self.thinking_level]),
            "DAILY_PI_SDK": str(self.install / "index.js"),
            "DAILY_PI_BUILTINS": str(self.install / "extensions/index.js"),
            "DAILY_PI_PROMPT_API": str(self.install / "core/system-prompt.js"),
        }.items():
            cmd += ["--setenv", key, value]
        cmd += ["--", str(self.launcher), "-p", "--mode", "json", "--no-session", "--offline",
                "--no-approve", "--exclude-tools", "codemode", "--extension", "/evaluation/pi_daily_probe.mjs"]
        if not expected:
            cmd += ["--no-mcp"]
        if prompt_file:
            if (self.profile / "APPEND_SYSTEM.md").is_file():
                cmd += ["--append-system-prompt", str(self.source / "APPEND_SYSTEM.md")]
            cmd += ["--append-system-prompt", "/evaluation/candidate-append.md"]
        if tools is not None:
            active = tools + expected
            cmd += ["--tools", ",".join(active)] if active else ["--no-tools"]
        return cmd + ["--", instruction]

    @staticmethod
    def _surface_file(manifest, relative):
        if not isinstance(relative, str) or manifest.is_protected(relative) or not manifest.base_dir:
            raise ValueError(f"Invalid Daily Pi editable path: {relative!r}")
        path = manifest.base_dir / relative
        if path.resolve() != path.absolute() or not path.is_file():
            raise ValueError(f"Daily Pi editable surface must be a regular file: {relative}")
        return path

    @classmethod
    def _read_prompt(cls, manifest):
        if "system_prompt" not in manifest.surfaces:
            return ""
        entry = manifest.surfaces["system_prompt"]
        return cls._surface_file(manifest, entry["path"] if isinstance(entry, dict) else entry).read_text()

    @classmethod
    def _read_tools(cls, manifest):
        if "tool_policy" not in manifest.surfaces:
            return {}
        entry = manifest.surfaces["tool_policy"]
        path = cls._surface_file(manifest, entry["path"] if isinstance(entry, dict) else entry)
        try:
            policy = yaml.safe_load(path.read_text())
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid Daily Pi tool policy: {path}") from exc
        if policy is None:
            return {}
        if not isinstance(policy, dict):
            raise ValueError("Daily Pi tool policy must be a YAML mapping.")
        return policy

    @classmethod
    def _skill_files(cls, manifest):
        files = {}
        for relative in manifest.skill_entries():
            file = cls._surface_file(manifest, relative)
            if file.name != "SKILL.md" or file.parent.name in files:
                raise ValueError("Daily Pi skill surfaces require unique <skill-name>/SKILL.md files.")
            files[file.parent.name] = file.read_bytes()
        return files

    def _probe(self, workspace, instruction, **options):
        result = subprocess.run(
            self._command(workspace, instruction, probe=True, **options),
            env={}, text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=90,
        )
        if result.returncode or result.stderr:
            raise RuntimeError(f"Daily Pi runtime inspection failed: {result.stderr.strip()[:3000]}")
        for line in result.stdout.splitlines():
            if line.startswith('{"type":"daily_runtime_probe"'):
                state = json.loads(line)
                state.pop("type")
                if (state.get("provider"), state.get("model"), state.get("thinking")) != (
                    self.provider, self.model["model_name"], self.thinking_level
                ):
                    raise RuntimeError("Daily Pi runtime selected a different model, provider or thinking level.")
                return state
        raise RuntimeError("Daily Pi did not emit a runtime inspection record.")

    def verify_source_config(self) -> None:
        if _read_daily_settings(self.source) != self._source_config:
            raise DailyProfileParityError(
                "Daily Pi baseline is not equivalent. Source settings or model configuration changed during preflight."
            )

    def compare(self, workspace, instruction: str) -> dict:
        source = self._probe(workspace(), instruction, source=True, selected=False)
        snapshot = self._probe(workspace(), instruction, selected=False)
        differences = sorted(key for key in source if source[key] != snapshot[key])
        report = {
            "version": self.version, "equivalent": not differences, "differences": differences,
            "source": source, "snapshot": snapshot,
        }
        if not differences and self.mcp_names:
            selected = self._probe(workspace(), instruction)
            report["selected_mcp"] = {
                "tools": self.mcp_names, "runtime": selected,
                "differences": sorted(key for key in snapshot if snapshot[key] != selected[key]),
            }
            comparable = dict(selected)
            for key in ("tools", "available_tools", "tool_definitions"):
                comparable[key] = [
                    tool for tool in selected[key]
                    if (tool if isinstance(tool, str) else tool["name"]) not in self.mcp_names
                ]
            comparable["system_prompt_sha256"] = selected["system_prompt_without_mcp_sha256"]
            comparable["extensions"] = [path for path in selected["extensions"] if path != "builtin:mcp"]
            comparable["commands"] = [
                command for command in selected["commands"]
                if command.get("sourceInfo", {}).get("path") != "builtin:mcp"
            ]
            unexpected = [key for key in source if source[key] != comparable[key]]
            report["equivalent"] = not unexpected
            report["differences"] = unexpected
        if report["equivalent"]:
            for name, content in self._skills.items():
                matches = [skill["filePath"] for skill in snapshot["skills"] if skill["name"] == name]
                if len(matches) != 1:
                    raise ValueError(f"Manifest skill {name!r} must match one discovered daily skill.")
                target = matches[0]
                for dest, (_, copy) in self.resources.items():
                    path = Path(target)
                    if path.is_relative_to(dest):
                        relative = path.relative_to(dest)
                        candidate = copy / relative
                        if (candidate.resolve().is_relative_to(copy.resolve()) and candidate.is_file()
                                and candidate.read_bytes() == content):
                            self._skill_targets[name] = target
                            break
                if self._skill_targets.get(name) != target:
                    raise ValueError(f"Manifest skill {name!r} must match the frozen daily SKILL.md.")
        return report

    def validate_patches(self, candidate):
        self.validate_patch_surfaces(candidate, self._skill_entries)

    @staticmethod
    def validate_patch_surfaces(candidate, skill_entries):
        for patch in candidate.patches:
            if patch.surface not in EDITABLE:
                raise ValueError(f"Daily Pi candidate targeted frozen surface {patch.surface}.")
            if patch.surface == "system_prompt" and patch.operation != "append_content":
                raise ValueError("Daily Pi system prompt patches require append_content.")
            if patch.surface == "skills" and (
                patch.target_file not in skill_entries or Path(patch.target_file).name != "SKILL.md"
            ):
                raise ValueError("Daily Pi skill patches must target a declared SKILL.md exactly.")

    @staticmethod
    def selected_tools(policy, baseline):
        selection_keys = {"core_tools", "use_default_tools"}
        if ({key: value for key, value in policy.items() if key not in selection_keys}
                != {key: value for key, value in baseline.items() if key not in selection_keys}):
            raise ValueError("Daily Pi tool patches may only select tools.")
        tools = None
        if "use_default_tools" in policy and type(policy["use_default_tools"]) is not bool:
            raise ValueError("Daily Pi use_default_tools must be boolean.")
        if policy != baseline and not policy.get("use_default_tools"):
            tools = policy.get("core_tools")
            if (not isinstance(tools, list) or len({str(tool) for tool in tools}) != len(tools) or
                    any(not isinstance(tool, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", tool)
                        or tool.startswith("mcp__") or tool == "codemode" for tool in tools)):
                raise ValueError("Daily Pi tool selection requires exact non-MCP tool names.")
        return tools

    def validate_candidate(self, manifest: HarnessManifest):
        identity = manifest.evaluation_identity()
        is_baseline = (identity["id"], identity["version"]) == (
            self._baseline["id"], self._baseline["version"]
        )
        if is_baseline and identity != self._baseline:
            raise ValueError("The daily baseline manifest changed after the profile was frozen.")
        if identity["model"] != self.model or identity["surfaces"] != self._baseline["surfaces"]:
            raise ValueError("Daily Pi candidates must keep the frozen model and manifest surfaces.")
        for name, files in identity["files"].items():
            if name not in EDITABLE and files != self._baseline["files"][name]:
                raise ValueError(f"Daily Pi candidate changed frozen surface {name}.")
        prompt = self._read_prompt(manifest)
        if not prompt.startswith(self._prompt):
            raise ValueError("Daily Pi system prompt patches must append to the manifest prompt.")
        policy = self._read_tools(manifest)
        tools = self.selected_tools(policy, self._tools)
        if tools is not None:
            inventories = [
                set(state["available_tools"]) for state in self.identity.get("runtime", {}).values()
            ]
            available = set.intersection(*inventories) if inventories else set()
            unavailable = sorted(set(tools) - available)
            if unavailable:
                raise CandidateEvaluationError(f"Unavailable daily Pi tools: {', '.join(unavailable)}.")
        skills = {name: content for name, content in self._skill_files(manifest).items()
                  if self._skills.get(name) != content}
        if not skills.keys() <= self._skill_targets.keys():
            raise ValueError("Daily Pi candidate changed an undeclared or undiscovered skill.")
        return prompt[len(self._prompt):].strip(), tools, skills

    def run_task(self, task_id, instruction, workspace_dir, harness, timeout_sec=120):
        start = time.monotonic()
        prompt, tools, skills = self.validate_candidate(harness)
        with tempfile.TemporaryDirectory(dir=self.root) as temporary:
            overlays = {}
            for index, (name, content) in enumerate(skills.items()):
                copy = Path(temporary) / str(index)
                copy.write_bytes(content)
                overlays[self._skill_targets[name]] = copy
            prompt_file = None
            if prompt:
                prompt_file = Path(temporary) / "append.md"
                prompt_file.write_text(prompt, encoding="utf-8")
            command = self._command(
                Path(workspace_dir), instruction, prompt_file=prompt_file, tools=tools, overlays=overlays,
            )
            try:
                steps, passed, tokens, output, error = self._run_real_pi_json(
                    cmd=command, workspace=None, env={}, timeout_sec=timeout_sec, max_steps=0,
                    max_tool_errors=0, early_stop_on_repeated_failure=False, fail_on_infrastructure_error=True,
                    required_event="daily_runtime_ready",
                )
            except PiProcessError as exc:
                if exc.returncode == 79:
                    raise CandidateEvaluationError(str(exc)) from exc
                raise
        return ExecutionTrace(
            task_id=task_id, harness_id=harness.harness_id, model_name=self.model["model_name"],
            passed=passed, steps=steps, total_tokens=tokens, verifier_output=output,
            error_summary=error, total_latency_ms=(time.monotonic() - start) * 1000,
        )
