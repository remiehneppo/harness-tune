"""Pi Coding Agent adapter."""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from harness_tune.agents.base import AbstractCodingAgent
from harness_tune.agents.pi_discovery import (
    SAFE_COMPAT_KEYS,
    get_enhanced_env,
    resolve_host_pi_bundle,
    resolve_provider_compat,
    resolve_user_profile_paths,
    write_isolated_container_models_json,
)
from harness_tune.agents.pi_parser import PiNdjsonTraceParser, PiProcessError
from harness_tune.agents.pi_simulator import simulate_pi_execution
from harness_tune.core.manifest import HarnessManifest, ModelProfile
from harness_tune.core.trace import ExecutionTrace, StepTrace

VALID_PI_TOOLS = {"read", "write", "edit", "bash", "grep", "find", "ls"}

__all__ = [
    "PiCodingAgent",
    "PiNdjsonTraceParser",
    "PiProcessError",
    "PiRunOptions",
    "SAFE_COMPAT_KEYS",
    "VALID_PI_TOOLS",
]


@dataclass(frozen=True)
class PiRunOptions:
    """Execution bounds and failure handling flags for a real Pi subprocess run."""

    timeout_sec: int
    max_steps: int = 25
    max_tool_errors: int = 2
    early_stop_on_repeated_failure: bool = True
    fail_on_infrastructure_error: bool = False
    required_event: Optional[str] = None


class PiCodingAgent(AbstractCodingAgent):
    """Adapter for Pi Coding Agent (@earendil-works/pi-coding-agent)."""

    def __init__(
        self,
        pi_executable: Optional[str] = "pi",
        mode: str = "auto",  # "auto", "real", "simulated"
        provider: Optional[str] = None,
        thinking_level: Optional[str] = None,
        use_user_profile: bool = False,
        user_skills_dir: Optional[str | Path] = None,
    ):
        self.pi_executable = pi_executable
        self.mode = mode
        self.provider = provider
        self.thinking_level = thinking_level
        self.use_user_profile = use_user_profile
        self.user_skills_dir = Path(user_skills_dir).expanduser().resolve() if user_skills_dir else None

    @staticmethod
    def _get_enhanced_env() -> Dict[str, str]:
        return get_enhanced_env()

    @staticmethod
    def resolve_host_pi_bundle() -> Tuple[Path, Path]:
        return resolve_host_pi_bundle()

    @staticmethod
    def resolve_user_profile_paths(
        user_skills_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        return resolve_user_profile_paths(user_skills_dir)

    @staticmethod
    def resolve_provider_compat(provider_name: str) -> Optional[Dict[str, Any]]:
        return resolve_provider_compat(provider_name)

    @staticmethod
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
        write_isolated_container_models_json(
            target_dir=target_dir,
            base_url=base_url,
            model_profile=model_profile,
            packages=packages,
            compat=compat,
            api=api,
            modalities=modalities,
        )

    @staticmethod
    def load_yaml_surface(harness: HarnessManifest, surface_key: str) -> Dict[str, Any]:
        """Load a YAML surface mapping from ``harness``, raising ValueError on malformed YAML."""
        rel_path = harness.surface_path(surface_key)
        if not rel_path or not harness.base_dir:
            return {}
        target = harness.base_dir / rel_path
        if not target.exists():
            return {}
        try:
            loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"Invalid YAML surface '{surface_key}' at {target}: {exc}") from exc
        if loaded is not None and not isinstance(loaded, dict):
            raise ValueError(f"YAML surface '{surface_key}' at {target} must be a mapping.")
        return loaded or {}

    _load_yaml_surface = load_yaml_surface

    @staticmethod
    def _load_system_prompt(harness: HarnessManifest) -> str:
        rel_path = harness.surface_path("system_prompt")
        if not rel_path or not harness.base_dir:
            return ""
        p_path = harness.base_dir / rel_path
        return p_path.read_text(encoding="utf-8") if p_path.exists() else ""

    @staticmethod
    def resolve_skill_rel_paths(harness: HarnessManifest) -> List[str]:
        """Return existing skill file paths declared by ``harness`` relative to ``base_dir``."""
        if not harness.base_dir:
            return []
        valid_rels: List[str] = []
        for item in harness.skill_entries():
            entry = str(item)
            p = (harness.base_dir / entry).resolve()
            if p.exists() and p.is_file():
                valid_rels.append(entry)
        return valid_rels

    _resolve_skill_rel_paths = resolve_skill_rel_paths

    @staticmethod
    def _resolve_skill_paths(harness: HarnessManifest) -> List[Path]:
        if not harness.base_dir:
            return []
        return [
            (harness.base_dir / rel).resolve()
            for rel in PiCodingAgent.resolve_skill_rel_paths(harness)
        ]

    def _build_pi_flags(
        self,
        instruction: str,
        harness: HarnessManifest,
        system_prompt_content: str,
        runtime_config: Dict[str, Any],
        tool_config: Dict[str, Any],
        skill_args: List[str],
        use_user_profile: bool = False,
        skill_dirs: Optional[List[str]] = None,
    ) -> List[str]:
        flags: List[str] = [
            "-p", "--mode", "json", "--no-session", "--offline",
            "--no-mcp", "--no-context-files", "--no-prompt-templates", "--no-themes",
        ]
        if not use_user_profile:
            flags.extend(["--no-extensions", "--no-skills"])

        flags.extend(["--model", harness.model_profile.model_name])

        effective_provider = self.provider or harness.model_profile.provider
        if effective_provider and effective_provider not in ("unknown", ""):
            flags.extend(["--provider", effective_provider])

        effective_thinking = (
            self.thinking_level
            or runtime_config.get("thinking_level")
            or harness.model_profile.thinking_level
        )
        if effective_thinking:
            flags.extend(["--thinking", str(effective_thinking)])

        use_default_tools = bool(tool_config.get("use_default_tools", False))
        core_tools = tool_config.get("core_tools")
        if not use_default_tools and isinstance(core_tools, list):
            valid_tools = [str(t) for t in core_tools if str(t) in VALID_PI_TOOLS]
            if valid_tools:
                flags.extend(["--tools", ",".join(valid_tools)])

        if system_prompt_content.strip():
            flags.extend(["--system-prompt", system_prompt_content])
        for skill_dir in skill_dirs or []:
            flags.extend(["--skill", skill_dir])
        for skill_arg in skill_args:
            flags.extend(["--append-system-prompt", skill_arg])

        flags.extend(["--", instruction])
        return flags

    def build_command(
        self,
        pi_bin: str,
        instruction: str,
        harness: HarnessManifest,
        system_prompt_content: str,
        runtime_config: Dict[str, Any],
        tool_config: Dict[str, Any],
        skill_paths: List[Path],
        use_user_profile: bool = False,
        skill_dirs: Optional[List[str]] = None,
    ) -> List[str]:
        return [
            pi_bin,
            *self._build_pi_flags(
                instruction=instruction,
                harness=harness,
                system_prompt_content=system_prompt_content,
                runtime_config=runtime_config,
                tool_config=tool_config,
                skill_args=[str(p) for p in skill_paths],
                use_user_profile=use_user_profile,
                skill_dirs=skill_dirs,
            ),
        ]

    @staticmethod
    def _drain_process_stream(
        proc: subprocess.Popen[str],
        parser: PiNdjsonTraceParser,
        timeout_sec: int,
    ) -> Tuple[bool, bool, str]:
        line_queue: queue.Queue[Optional[str]] = queue.Queue()
        stderr_chunks: List[str] = []

        def _read_stdout() -> None:
            if proc.stdout is None:
                line_queue.put(None)
                return
            try:
                for line in proc.stdout:
                    line_queue.put(line)
            finally:
                line_queue.put(None)

        def _read_stderr() -> None:
            if proc.stderr is None:
                return
            for line in proc.stderr:
                stderr_chunks.append(line)

        t_out = threading.Thread(target=_read_stdout, daemon=True)
        t_err = threading.Thread(target=_read_stderr, daemon=True)
        t_out.start()
        t_err.start()

        deadline = time.monotonic() + timeout_sec
        timed_out = False
        early_stopped = False

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                proc.kill()
                break
            try:
                item = line_queue.get(timeout=min(0.25, remaining))
            except queue.Empty:
                if proc.poll() is not None and not t_out.is_alive():
                    break
                continue
            if item is None:
                break
            if parser.process_line(item):
                early_stopped = True
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break

        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
        t_out.join(timeout=1.0)
        t_err.join(timeout=1.0)
        return timed_out, early_stopped, "".join(stderr_chunks).strip()

    @staticmethod
    def _finalize_run_result(
        proc: subprocess.Popen[str],
        parser: PiNdjsonTraceParser,
        options: PiRunOptions,
        stream_outcome: Tuple[bool, bool, str],
    ) -> Tuple[List[StepTrace], bool, int, Optional[str], Optional[str]]:
        timed_out, early_stopped, stderr_text = stream_outcome
        steps = parser.finalize()

        if options.fail_on_infrastructure_error and (
            not timed_out and not early_stopped and (parser.api_error or proc.returncode != 0)
        ):
            raise PiProcessError(
                parser.api_error or f"Pi CLI exited with code {proc.returncode}: {stderr_text[:300]}",
                proc.returncode,
            )

        if options.required_event and options.required_event not in parser.seen_events:
            raise RuntimeError(f"Pi did not reach required runtime event: {options.required_event}")

        error_summary: Optional[str] = None
        if timed_out:
            error_summary = f"Pi agent execution timed out after {options.timeout_sec}s"
        elif early_stopped:
            error_summary = parser.early_stop_reason
        elif parser.api_error:
            error_summary = parser.api_error
        elif proc.returncode != 0:
            error_summary = (
                f"pi CLI exited with code {proc.returncode}: "
                f"{(stderr_text or parser.final_assistant_text)[:300]}"
            )

        passed = (
            proc.returncode == 0
            and not timed_out
            and not early_stopped
            and not parser.api_error
        )
        verifier_output = parser.final_assistant_text or stderr_text or None
        return steps, passed, parser.total_tokens, verifier_output, error_summary

    def _run_real_pi_json(
        self,
        cmd: List[str],
        workspace: Optional[Path],
        env: Optional[Dict[str, str]],
        options: PiRunOptions,
    ) -> Tuple[List[StepTrace], bool, int, Optional[str], Optional[str]]:
        parser = PiNdjsonTraceParser(
            max_steps=options.max_steps,
            max_consecutive_tool_errors=options.max_tool_errors,
            early_stop_on_repeated_failure=options.early_stop_on_repeated_failure,
        )
        proc = subprocess.Popen(
            cmd,
            cwd=str(workspace) if workspace else None,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        stream_outcome = self._drain_process_stream(proc, parser, options.timeout_sec)
        return self._finalize_run_result(proc, parser, options, stream_outcome)

    def run_isolated_trial(self, command_prefix, instruction, harness, timeout_sec):
        """Run Pi via a caller-provided sandbox command and apply manifest policies."""
        runtime = self.load_yaml_surface(harness, "runtime_policy")
        tools = self.load_yaml_surface(harness, "tool_policy")
        skills = [path.read_text(encoding="utf-8") for path in self._resolve_skill_paths(harness)]
        flags = self._build_pi_flags(
            instruction, harness, self._load_system_prompt(harness), runtime, tools, skills
        )
        options = PiRunOptions(
            timeout_sec=timeout_sec,
            max_steps=int(runtime.get("max_steps", 25)),
            max_tool_errors=int(runtime.get("max_consecutive_same_tool_errors", 2)),
            early_stop_on_repeated_failure=bool(runtime.get("early_stop_on_repeated_failure", True)),
            fail_on_infrastructure_error=True,
            required_event="agent_start",
        )
        steps, _, tokens, _, error = self._run_real_pi_json(
            cmd=[*command_prefix, *flags],
            workspace=None,
            env=None,
            options=options,
        )
        return {"tokens": tokens, "steps": len(steps), "agent_stop": error}

    @staticmethod
    def _resolve_container_node(container_id: str, pi_root: str) -> str:
        bundled_node = f"{pi_root}/bin/node"
        probe_bundled = subprocess.run(
            ["docker", "exec", container_id, bundled_node, "--version"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15,
        )
        if probe_bundled.returncode == 0:
            return bundled_node
        probe_sys = subprocess.run(
            ["docker", "exec", container_id, "sh", "-c", "command -v node"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15,
        )
        sys_node = probe_sys.stdout.strip()
        if probe_sys.returncode == 0 and sys_node:
            return sys_node
        raise RuntimeError(
            f"Bundled node failed ({probe_bundled.stderr.strip()}) and no system node found in container."
        )

    @staticmethod
    def _prepare_container_agent_dir(
        container_id: str, pi_root: str, effective_user_profile: bool
    ) -> None:
        prep_script = 'rm -rf /tmp/pi_agent && mkdir -p /tmp/pi_agent && cp -r "$1/agent_ro/." /tmp/pi_agent/'
        if effective_user_profile:
            prep_script += (
                ' && ([ ! -d "$1/user_git" ] || ln -sfn "$1/user_git" /tmp/pi_agent/git)'
                ' && ([ ! -d "$1/user_npm" ] || ln -sfn "$1/user_npm" /tmp/pi_agent/npm)'
            )
        prep = subprocess.run(
            ["docker", "exec", container_id, "sh", "-c", prep_script, "_", pi_root],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15,
        )
        if prep.returncode != 0:
            raise RuntimeError(f"Failed to prepare container /tmp/pi_agent: {prep.stderr.strip()}")

    @staticmethod
    def _resolve_container_skill_dirs(
        container_id: str, pi_root: str, effective_user_profile: bool
    ) -> List[str]:
        if not effective_user_profile:
            return []
        chk_skills = subprocess.run(
            ["docker", "exec", container_id, "test", "-d", f"{pi_root}/user_skills"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
        )
        return [f"{pi_root}/user_skills"] if chk_skills.returncode == 0 else []

    def run_task_in_container(
        self,
        task_id: str,
        instruction: str,
        container_id: str,
        harness: HarnessManifest,
        container_pi_root: str = "/opt/harness_pi",
        container_harness_dir: str = "/opt/harness_pi/harness",
        timeout_sec: int = 300,
    ) -> ExecutionTrace:
        """Execute Pi Coding Agent inside an already-running Docker container."""
        start_time = time.time()
        system_prompt_content = self._load_system_prompt(harness)
        runtime_config = self.load_yaml_surface(harness, "runtime_policy")
        tool_config = self.load_yaml_surface(harness, "tool_policy")
        skill_args = [
            f"{container_harness_dir.rstrip('/')}/{Path(rel).as_posix()}"
            for rel in self.resolve_skill_rel_paths(harness)
        ]

        effective_user_profile = self.use_user_profile or bool(runtime_config.get("use_user_profile", False))
        pi_root = container_pi_root.rstrip("/")
        node_exec = self._resolve_container_node(container_id, pi_root)
        self._prepare_container_agent_dir(container_id, pi_root, effective_user_profile)
        skill_dirs = self._resolve_container_skill_dirs(container_id, pi_root, effective_user_profile)

        pi_cli_js = f"{pi_root}/release/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js"
        pi_flags = self._build_pi_flags(
            instruction=instruction,
            harness=harness,
            system_prompt_content=system_prompt_content,
            runtime_config=runtime_config,
            tool_config=tool_config,
            skill_args=skill_args,
            use_user_profile=effective_user_profile,
            skill_dirs=skill_dirs,
        )
        cmd = [
            "docker", "exec", "-e", "PI_CODING_AGENT_DIR=/tmp/pi_agent", "-e", "PI_OFFLINE=1",
            container_id, node_exec, pi_cli_js, *pi_flags,
        ]
        options = PiRunOptions(
            timeout_sec=timeout_sec,
            max_steps=int(runtime_config.get("max_steps", 25)),
            max_tool_errors=int(runtime_config.get("max_consecutive_same_tool_errors", 2)),
            early_stop_on_repeated_failure=bool(runtime_config.get("early_stop_on_repeated_failure", True)),
            fail_on_infrastructure_error=True,
        )
        steps, passed, total_tokens, verifier_output, error_summary = self._run_real_pi_json(
            cmd=cmd, workspace=None, env=None, options=options
        )
        return ExecutionTrace(
            task_id=task_id,
            harness_id=harness.harness_id,
            model_name=harness.model_profile.model_name,
            passed=passed,
            steps=steps,
            total_tokens=total_tokens,
            total_latency_ms=(time.time() - start_time) * 1000.0,
            error_summary=error_summary,
            verifier_output=verifier_output,
        )

    def run_task(
        self,
        task_id: str,
        instruction: str,
        workspace_dir: str,
        harness: HarnessManifest,
        timeout_sec: int = 120,
    ) -> ExecutionTrace:
        start_time = time.time()
        ws = Path(workspace_dir).resolve()
        ws.mkdir(parents=True, exist_ok=True)

        system_prompt_content = self._load_system_prompt(harness)
        runtime_config = self.load_yaml_surface(harness, "runtime_policy")
        tool_config = self.load_yaml_surface(harness, "tool_policy")
        skill_paths = self._resolve_skill_paths(harness)

        options = PiRunOptions(
            timeout_sec=timeout_sec,
            max_steps=int(runtime_config.get("max_steps", 25)),
            max_tool_errors=int(runtime_config.get("max_consecutive_same_tool_errors", 2)),
            early_stop_on_repeated_failure=bool(runtime_config.get("early_stop_on_repeated_failure", True)),
        )
        effective_user_profile = self.use_user_profile or bool(runtime_config.get("use_user_profile", False))
        skill_dirs: List[str] = []
        if effective_user_profile:
            profile_paths = self.resolve_user_profile_paths(self.user_skills_dir)
            if profile_paths.get("skills_dir"):
                skill_dirs.append(str(profile_paths["skills_dir"]))

        env = self._get_enhanced_env()
        pi_bin = (
            shutil.which(self.pi_executable, path=env.get("PATH"))
            if (self.pi_executable and self.mode != "simulated")
            else None
        )

        if self.mode == "real" and not pi_bin:
            return ExecutionTrace(
                task_id=task_id,
                harness_id=harness.harness_id,
                model_name=harness.model_profile.model_name,
                passed=False,
                steps=[],
                total_tokens=0,
                total_latency_ms=(time.time() - start_time) * 1000.0,
                error_summary=f"pi CLI executable '{self.pi_executable}' not found in PATH",
                verifier_output=None,
            )

        if pi_bin and self.mode != "simulated":
            cmd = self.build_command(
                pi_bin=pi_bin,
                instruction=instruction,
                harness=harness,
                system_prompt_content=system_prompt_content,
                runtime_config=runtime_config,
                tool_config=tool_config,
                skill_paths=skill_paths,
                use_user_profile=effective_user_profile,
                skill_dirs=skill_dirs,
            )
            try:
                steps, passed, total_tokens, verifier_output, error_summary = self._run_real_pi_json(
                    cmd=cmd, workspace=ws, env=env, options=options
                )
            except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as ex:
                steps, passed, total_tokens, verifier_output, error_summary = [], False, 0, None, str(ex)
        else:
            steps, passed, verifier_output, error_summary = simulate_pi_execution(
                instruction=instruction, workspace=ws, system_prompt=system_prompt_content
            )
            total_tokens = sum(s.tokens_used for s in steps) or 1500

        return ExecutionTrace(
            task_id=task_id,
            harness_id=harness.harness_id,
            model_name=harness.model_profile.model_name,
            passed=passed,
            steps=steps,
            total_tokens=total_tokens,
            total_latency_ms=(time.time() - start_time) * 1000.0,
            error_summary=error_summary,
            verifier_output=verifier_output,
        )
