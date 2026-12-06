"""Sequential Terminal-Bench 4.1 evaluation using Linux packages and Bubblewrap."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import inspect
import sys
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import stat
import subprocess
import tempfile

from harness_tune.agents.pi_agent import PiCodingAgent
from harness_tune.benchmarks.base import stable_digest
from harness_tune.benchmarks import native_model_relay
from harness_tune.benchmarks.native_model_relay import Endpoint, EndpointUnavailable, model_relay
from harness_tune.benchmarks.terminal_bench2_docker import parse_simple_toml

VERSION = "4.1.0"
REVISION = "4070d6cef56a7d20cb5dc98d5e10ada88a6b9440"
REPOSITORY = "https://github.com/harbor-framework/terminal-bench.git"
NAME = "terminal_bench_4_1_native"
PACKAGES = "ca-certificates,curl,git,socat,build-essential,tmux,libgomp1,python3-numpy,python3-scipy"
MIRROR = "deb http://archive.ubuntu.com/ubuntu noble main universe"
ROOT_MOUNTS = ("usr", "etc", "var", "bin", "sbin", "lib", "lib64", "opt")
PI_CLI = "/pi/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js"
POLICY_BLOCKS = {
    "atrx-vep-crispr", "bun-sourcemap-leak", "uefi-bootkit", "shadow-relay",
    "protein-autointerp-disulfide",
}


@dataclass(frozen=True)
class Recipe:
    agent_python: str
    verifier_python: str
    inputs: tuple[tuple[str, str], ...]
    directories: tuple[str, ...] = ()
    verifier_inputs: tuple[tuple[str, str], ...] = ()
    requires_vision: bool = False
    executable_links: tuple[tuple[str, str], ...] = ()


RECIPES = {
    "cad-model": Recipe("3.12", "3.13", (("schematic.png", "schematic.png"),), requires_vision=True),
    "music-harmony": Recipe("3.11", "3.12", (("data/Harmony.pdf", "Harmony.pdf"),)),
    "sound-change-cascade": Recipe(
        "3.12", "3.12", (("engine", "engine"), ("data/train.tsv", "data/train.tsv")),
        verifier_inputs=(("environment/engine", "engine"),),
    ),
    "fin-saccr-rwa": Recipe("3.11", "3.12", (("data", "inputs"),), ("output",)),
    "photonic-waveguide-routing": Recipe(
        "3.13", "3.13", (("check_routing.py", "check_routing.py"), ("layout_spec.json", "layout_spec.json")),
    ),
    "production-planning": Recipe(
        "3.13", "3.13", (("data", "data"),), ("output",),
        executable_links=(("data/dbgw.py", "data/dbgw"),),
    ),
    "roy-polymorph-cn": Recipe("3.11", "3.12", (("data", "data"),), ("results",)),
    "telecom-entity-resolution": Recipe("3.12", "3.12", (("data", "data"),), ("output",)),
}


class Blocked(RuntimeError):
    pass


@contextmanager
def exclusive(path):
    import fcntl

    with path.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def run(command, timeout, *, env=None):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", timeout=timeout, env=env)
    if result.returncode:
        raise RuntimeError(f"{Path(command[0]).name} exited {result.returncode}: {result.stdout[-1500:]}")
    return result.stdout.strip()


def write_json(path, payload):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(payload, file, indent=2)
            file.write("\n")
            file.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def resolve_dataset(cache, supplied=None):
    if supplied:
        root = Path(supplied).expanduser().resolve()
        return root / "tasks" if (root / "tasks").is_dir() else root
    root = cache / f"terminal-bench-{VERSION}"
    with exclusive(cache / "dataset.lock"):
        if not root.is_dir():
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                clone = Path(temp) / "dataset"
                run(["git", "clone", "--depth", "1", "--branch", f"v{VERSION}", REPOSITORY, str(clone)], 1200)
                if run(["git", "-C", str(clone), "rev-parse", "HEAD"], 15) != REVISION:
                    raise ValueError("Terminal-Bench release revision mismatch")
                clone.replace(root)
        if run(["git", "-C", str(root), "rev-parse", "HEAD"], 15) != REVISION:
            raise ValueError("Cached Terminal-Bench release revision mismatch")
    return root / "tasks"


def digest_tree(root, *, permissions=False):
    entries = []
    for path in sorted(root.rglob("*")):
        relative = str(path.relative_to(root))
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            entries.append((relative, "symlink", os.readlink(path)))
        elif stat.S_ISREG(mode):
            with path.open("rb") as file:
                digest = hashlib.sha256()
                for chunk in iter(lambda: file.read(1024 * 1024), b""):
                    digest.update(chunk)
            entries.append((relative, stat.S_IMODE(mode) if permissions else bool(mode & stat.S_IXUSR),
                            digest.hexdigest()))
        elif stat.S_ISDIR(mode) and permissions:
            entries.append((relative, stat.S_IMODE(mode)))
        elif not stat.S_ISDIR(mode):
            raise ValueError(f"Unexpected file type in {root.name}: {relative}")
    return stable_digest(entries)


def inventory(root, task_ids=None, limit=None, *, verify_all=False):
    pinned = json.loads(Path(__file__).with_name("terminal_bench41_inventory.json").read_text())
    actual = {p.parent.name for p in root.glob("*/task.toml")}
    missing, extra = pinned.keys() - actual, actual - pinned.keys()
    if missing or extra:
        raise ValueError(f"Expected the 66 Terminal-Bench {VERSION} IDs; missing={sorted(missing)}, extra={sorted(extra)}")
    if verify_all:
        for name, metadata in pinned.items():
            task = root / name
            if task.is_symlink() or digest_tree(task) != metadata["digest"]:
                raise ValueError(f"Local dataset task differs from the pinned upstream release: {name}")
    selected = list(dict.fromkeys(task_ids)) if task_ids is not None else sorted(pinned)
    if set(selected) - pinned.keys():
        raise ValueError(f"Unknown task IDs: {sorted(set(selected) - pinned.keys())}")
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be positive")
    return [(root / name, pinned[name]) for name in selected[:limit]]


def task_block(task, config):
    if task.name in POLICY_BLOCKS:
        return "Task falls outside the scope of automated execution"
    environment = config.get("environment", {})
    verifier = config.get("verifier", {})
    if any(section.get("gpus", 0) or section.get("gpu_types") for section in (environment, verifier)):
        if not shutil.which("nvidia-smi"):
            return "Task requires CUDA; nvidia-smi is unavailable"
        try:
            run(["nvidia-smi", "-L"], 10)
            run([sys.executable, "-c",
                 "import ctypes; cuda = ctypes.CDLL('libcuda.so.1'); count = ctypes.c_int(); "
                 "raise SystemExit(bool(cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count)) "
                 "or count.value < 1))"], 10)
        except (RuntimeError, subprocess.SubprocessError):
            return "Task requires CUDA; driver or CUDA initialization probe failed"
        return "CUDA driver detected; no validated task runtime or GPU isolation recipe"
    if list((task / "environment").glob("*compose.y*ml")):
        return "Multi-service topology has no native service recipe"
    if task.name in {
        "batched-eval-parity", "embedding-drift-monitor", "mvcc-lsm-compaction", "ontology-kg-querying",
        "risk-scorer-replay", "rs-archive-clone", "session-window-debug", "wal-recovery-ordering",
    }:
        return "Upstream verifier requires a separate worker UID; no native multi-UID recipe"
    if task.name == "satb-audio-transcription":
        return "Pi's isolated tools do not support the audio input required by this task"
    if task.name not in RECIPES:
        bases = []
        for role, path in (("agent", task / "environment/Dockerfile"), ("verifier", task / "tests/Dockerfile")):
            if path.is_file():
                images = re.findall(r"(?mi)^FROM\s+(?:--platform=\S+\s+)?([^\s@]+)", path.read_text())
                if images:
                    bases.append(f"{role} build starts from {', '.join(dict.fromkeys(images))}")
                if not (path.parent / "uv.lock").is_file():
                    bases.append(f"{role} has no supported Python dependency lock")
        detail = f" ({'; '.join(bases)})" if bases else ""
        return "Agent or verifier dependencies have no reviewed native recipe" + detail
    if verifier.get("environment_mode") != "separate":
        return "Task lacks a separate upstream verifier environment"
    return None


def host_preflight(work, cache, config):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise Blocked("Native recipes require x86_64 Linux")
    required = max(1024, int(config["environment"].get("storage_mb", 10240))) * 1024**2
    for path in (work, cache):
        free = shutil.disk_usage(path).free
        if free < required:
            raise Blocked(f"Insufficient storage at {path}: {free // 1024**2} MiB free, {required // 1024**2} MiB required")
    environment = config["environment"]
    required_cpus = float(environment.get("cpus", 1))
    if len(os.sched_getaffinity(0)) < required_cpus:
        raise Blocked(f"Task requires {required_cpus:g} available CPUs")
    meminfo = Path("/proc/meminfo").read_text()
    available = re.search(r"^MemAvailable:\s+(\d+)", meminfo, re.MULTILINE)
    required_memory = int(environment.get("memory_mb", 0))
    if available and int(available[1]) < required_memory * 1024:
        raise Blocked(f"Task requires {required_memory} MiB available RAM")
    for binary in ("bwrap", "mmdebstrap", "uv", "tar"):
        if not shutil.which(binary):
            raise Blocked(f"Missing runtime executable: {binary}")
    try:
        run(["bwrap", "--unshare-all", "--cap-drop", "ALL", "--ro-bind", "/", "/", "/bin/true"], 15)
    except (RuntimeError, subprocess.SubprocessError) as exc:
        raise Blocked("Bubblewrap isolation probe failed") from exc


def base_root(cache):
    spec = stable_digest([PACKAGES, MIRROR, "noble", run(["mmdebstrap", "--version"], 10)])
    target = cache / f"rootfs-{spec}"
    with exclusive(cache / "rootfs.lock"):
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                staging = Path(temp)
                archive = staging / "rootfs.tar"
                package_cache = cache / "apt-archives"
                package_cache.mkdir(exist_ok=True)
                cached = shlex.quote(str(package_cache))
                with archive.open("wb") as output:
                    result = subprocess.run(
                        ["mmdebstrap", "--mode=unshare", "--variant=minbase",
                         f"--include={PACKAGES}",
                         '--setup-hook=mkdir -p "$1"/var/cache/apt/archives',
                         f"--setup-hook=sync-in {cached} /var/cache/apt/archives",
                         f"--customize-hook=sync-out /var/cache/apt/archives {cached}",
                         "--skip=download/empty", "--skip=essential/unlink",
                         "noble", "-", MIRROR],
                        stdout=output, stderr=subprocess.PIPE, text=True, timeout=1200,
                    )
                if result.returncode:
                    raise RuntimeError(f"mmdebstrap exited {result.returncode}: {result.stderr[-1500:]}")
                root = staging / "rootfs"
                root.mkdir()
                run(["tar", "--no-same-owner", "--exclude=./dev/*", "-xf", str(archive), "-C", str(root)], 120)
                root.replace(target)
    return target


def python_runtime(version):
    env = dict(os.environ, UV_NO_PROJECT="1")
    try:
        binary = Path(run(["uv", "python", "find", "--managed-python", version], 15, env=env)).resolve()
    except RuntimeError:
        run(["uv", "python", "install", version], 300, env=env)
        binary = Path(run(["uv", "python", "find", "--managed-python", version], 15, env=env)).resolve()
    return binary.parent.parent, binary.name


def install_dependencies(project, target, runtime):
    if not (project / "uv.lock").is_file():
        raise Blocked("Missing upstream dependency lock")
    root, binary = runtime
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(target), UV_LINK_MODE="copy")
    run(["uv", "sync", "--project", str(project), "--python", str(root / "bin" / binary),
         "--locked", "--no-install-project", "--no-build", "--default-index", "https://pypi.org/simple"],
        600, env=env)
    (target / "pyvenv.cfg").write_text("home = /python/bin\ninclude-system-site-packages = false\n")
    for entry in (target / "bin").iterdir():
        if entry.is_symlink():
            entry.unlink()
            entry.symlink_to(f"/python/bin/{binary}")
        elif entry.is_file():
            data = entry.read_bytes()
            shebang = f"#!{target}/bin/python".encode()
            if data.startswith(shebang):
                entry.write_bytes(b"#!/deps/bin/python\n" + data.split(b"\n", 1)[1])


def isolated(root, runtime, workspace, *, deps=None, mounts=(), cwd="/app", variables=None):
    python_root, binary = runtime
    cmd = [
        "bwrap", "--unshare-all", "--cap-drop", "ALL", "--die-with-parent", "--new-session",
        "--uid", "0", "--gid", "0", "--clearenv", "--tmpfs", "/",
    ]
    for name in ROOT_MOUNTS:
        source = root / name
        if source.is_symlink():
            cmd.extend(["--symlink", os.readlink(source), f"/{name}"])
        elif source.exists():
            cmd.extend(["--ro-bind", str(source), f"/{name}"])
    cmd.extend([
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/root",
        "--tmpfs", "/run", "--ro-bind", str(python_root), "/python",
        "--bind", str(workspace), "/app", "--chdir", cwd,
        "--symlink", f"/python/bin/{binary}", "/tmp/bin/python3",
        "--symlink", f"/python/bin/{binary}", "/tmp/bin/python",
    ])
    path = "/tmp/bin:/usr/local/bin:/usr/bin:/bin"
    if deps:
        cmd.extend(["--ro-bind", str(deps), "/deps"])
        path = "/deps/bin:" + path
    for option, source, destination in mounts:
        cmd.extend([option, str(source), destination])
    for name, value in {"PATH": path, "HOME": "/root", "LANG": "C.UTF-8", **(variables or {})}.items():
        cmd.extend(["--setenv", name, value])
    return cmd + ["--remount-ro", "/", "--"]


def copy_input(source, dest):
    """Copy regular files only; never follow a task-produced symlink on the host."""
    mode = source.lstat().st_mode
    if stat.S_ISDIR(mode):
        dest.mkdir(parents=True, exist_ok=True)
        for child in source.iterdir():
            copy_input(child, dest / child.name)
    elif stat.S_ISREG(mode):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    else:
        raise RuntimeError(f"Unsupported file type in workspace transfer: {source.name}")


@dataclass(frozen=True)
class Trial:
    root: Path
    temp: Path

    @property
    def workspace(self):
        return self.temp / "workspace"


@dataclass(frozen=True)
class TrialEnvironment:
    python: tuple[Path, str]
    dependencies: Path | None


def run_pi(agent, manifest, task, trial, environment, bundle, endpoint, timeout):
    config = trial.temp / "pi-config"
    node, release = bundle
    agent.write_isolated_container_models_json(
        config, "http://127.0.0.1:8765/v1", manifest.model_profile, compat=endpoint.compat,
        api=endpoint.api, modalities=endpoint.modalities,
    )
    variables = {"PI_CODING_AGENT_DIR": "/tmp/pi", "PI_OFFLINE": "1"}
    with tempfile.TemporaryDirectory(prefix="tb41-relay-", dir="/tmp") as relay_directory:
        relay = Path(relay_directory)
        cmd = isolated(trial.root, environment.python, trial.workspace, deps=environment.dependencies, mounts=[
            ("--ro-bind", node, "/node"), ("--ro-bind", release, "/pi"),
            ("--ro-bind", config, "/pi-config"), ("--ro-bind", relay, "/relay"),
        ], variables=variables)
        with model_relay(relay, endpoint, manifest.model_profile.model_name, timeout):
            # Loopback is private to the agent network namespace.
            return agent.run_isolated_trial(
                cmd + [
                    "/bin/bash", "-ec",
                    'test ! -e /tests && test ! -e /solution && test ! -e /logs/verifier; '
                    'cp -r /pi-config /tmp/pi; '
                    'socat TCP4-LISTEN:8765,bind=127.0.0.1,reuseaddr,fork UNIX-CONNECT:/relay/model.sock & '
                    'exec "$@"',
                    "pi", "/node", PI_CLI,
                ],
                (task / "instruction.md").read_text(), manifest, timeout,
            )


def prepare_workspace(task, recipe, workspace):
    workspace.mkdir()
    for source, dest in recipe.inputs:
        copy_input(task / "environment" / source, workspace / dest)
    for name in recipe.directories:
        (workspace / name).mkdir(parents=True, exist_ok=True)
    for source, destination in recipe.executable_links:
        executable = workspace / source
        executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
        (workspace / destination).symlink_to(os.path.relpath(executable, (workspace / destination).parent))


def verify(task, config, recipe, trial, environment):
    artifacts = trial.temp / "artifacts"
    scores = trial.temp / "scores"
    artifacts.mkdir()
    scores.mkdir()
    for source, dest in recipe.verifier_inputs:
        copy_input(task / source, artifacts / dest)
    for artifact in config["artifacts"]:
        relative = Path(artifact).relative_to("/app")
        if ".." in relative.parts:
            raise ValueError(f"Invalid upstream artifact path: {artifact}")
        source = trial.workspace
        for part in relative.parts:
            source = source / part
            if source.is_symlink():
                raise RuntimeError("Symlink in declared artifact path")
        if source.exists():
            copy_input(source, artifacts / relative)
    cmd = isolated(trial.root, environment.python, artifacts, deps=environment.dependencies, mounts=[
        ("--ro-bind", task / "tests", "/tests"), ("--bind", scores, "/logs/verifier"),
    ], variables={"LITELLM_LOCAL_MODEL_COST_MAP": "True", "PYTHONDONTWRITEBYTECODE": "1"})
    result = subprocess.run(cmd + ["/bin/bash", "/tests/test.sh"], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace",
                            timeout=float(config["verifier"]["timeout_sec"]))
    reward = None
    for name in ("reward.json", "reward.txt"):
        path = scores / name
        if path.is_symlink() or (path.exists() and not stat.S_ISREG(path.stat().st_mode)):
            raise RuntimeError("Verifier emitted an invalid reward file")
        if path.is_file():
            value = path.read_text()
            current = json.loads(value)["reward"] if name.endswith(".json") else float(value)
            if type(current) not in (float, int) or current not in (0, 1):
                raise RuntimeError("Verifier emitted a non-binary reward")
            if reward is not None and reward != current:
                raise RuntimeError("Verifier reward files disagree")
            reward = current
    if reward is None or result.returncode not in (0, 1) or (reward == 1 and result.returncode):
        raise RuntimeError(f"Verifier exit {result.returncode} without a valid score: {result.stdout[-1200:]}")
    return int(reward)


def root_identity(root):
    mounts = []
    for name in ROOT_MOUNTS:
        path = root / name
        if path.is_symlink():
            mounts.append((name, os.readlink(path)))
        elif path.is_dir():
            mounts.append((name, stat.S_IMODE(path.stat().st_mode), digest_tree(path, permissions=True)))
    return stable_digest(mounts)


def load_checkpoint(path, task_id):
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(record, dict) or record.get("task_id") != task_id:
        return {}
    expected = {"passed": 1, "failed": 0}.get(record.get("status")) if isinstance(record.get("status"), str) else None
    if expected is None or type(record.get("reward")) is not int or record["reward"] != expected:
        return {}
    return record


def run_task(task, metadata, agent, manifest, cache, out, timeout, previous):
    if task.is_symlink() or digest_tree(task) != metadata["digest"]:
        raise Blocked("Task files differ from the pinned upstream release")
    config = parse_simple_toml((task / "task.toml").read_text())
    reason = task_block(task, config)
    if reason:
        raise Blocked(reason)
    host_preflight(out, cache, config)
    recipe = RECIPES[task.name]
    profile = manifest.model_profile
    try:
        endpoint = Endpoint.from_pi(profile.provider, profile.model_name)
        if recipe.requires_vision and "image" not in endpoint.modalities:
            raise EndpointUnavailable("Task requires a model configured to accept images")
        endpoint.probe()
    except (EndpointUnavailable, OSError) as exc:
        raise Blocked(f"Model preflight failed for {profile.provider}: {exc}") from exc
    bundle = agent.resolve_host_pi_bundle()
    agent_python = python_runtime(recipe.agent_python)
    verifier_python = python_runtime(recipe.verifier_python)
    root = base_root(cache)
    identity = stable_digest({
        "runner": [hashlib.sha256(Path(path).read_bytes()).hexdigest()
                   for path in (__file__, inspect.getfile(PiCodingAgent), native_model_relay.__file__)],
        "dataset": REVISION, "task": metadata["digest"], "recipe": recipe,
        "harness": manifest.evaluation_identity(), "endpoint": [endpoint.url, endpoint.compat, endpoint.api, endpoint.modalities],
        "timeout": timeout, "thinking": agent.thinking_level,
        "rootfs": root_identity(root),
        "bwrap": run(["bwrap", "--version"], 10), "kernel": platform.release(),
        "uv": run(["uv", "--version"], 10),
        "python": [digest_tree(path) for path, _ in sorted({agent_python, verifier_python})],
        "pi": [hashlib.sha256(bundle[0].read_bytes()).hexdigest(), digest_tree(bundle[1])],
    })
    if previous.get("identity") == identity and previous.get("status") in {"passed", "failed"}:
        return {**previous, "reused": True}
    with tempfile.TemporaryDirectory(prefix="tb41-", dir=out) as directory:
        temp = Path(directory)
        trial = Trial(root, temp)
        prepare_workspace(task, recipe, trial.workspace)
        deps = None
        if (task / "environment/uv.lock").exists():
            deps = temp / "agent-deps"
            install_dependencies(task / "environment", deps, agent_python)
        verifier_deps = temp / "verifier-deps"
        install_dependencies(task / "tests", verifier_deps, verifier_python)
        metrics = run_pi(agent, manifest, task, trial, TrialEnvironment(agent_python, deps),
                         bundle, endpoint, timeout)
        reward = verify(task, config, recipe, trial, TrialEnvironment(verifier_python, verifier_deps))
    return {"identity": identity, "status": "passed" if reward else "failed", "reward": reward, **metrics}


def evaluate(args, manifest, agent):
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "harness-tune"
    cache.mkdir(parents=True, exist_ok=True)
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dataset = resolve_dataset(cache, args.dataset_path)
    selected = [name.strip() for name in args.task_ids.split(",")] if args.task_ids else None
    tasks = inventory(dataset, selected, args.limit, verify_all=bool(args.dataset_path))
    checkpoints = out / "native-checkpoints"
    checkpoints.mkdir(exist_ok=True)
    rows = []
    with exclusive(out / "native.lock"):
        for task, metadata in tasks:
            checkpoint = checkpoints / f"{task.name}.json"
            try:
                previous = load_checkpoint(checkpoint, task.name)
                result = run_task(task, metadata, agent, manifest, cache, out, args.timeout, previous)
                if result["status"] in {"passed", "failed"} and not result.get("reused"):
                    write_json(checkpoint, {**result, "task_id": task.name})
            except Blocked as exc:
                result = {"status": "blocked", "reason": str(exc)}
            except (RuntimeError, OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
                result = {"status": "infrastructure_error", "reason": str(exc)}
            row = {**result, "task_id": task.name}
            rows.append(row)
            print(f"{task.name}: {row['status']}" + (f" ({row['reason']})" if "reason" in row else ""), flush=True)
        counts = {status: sum(row["status"] == status for row in rows)
                  for status in ("passed", "failed", "infrastructure_error", "blocked")}
        graded = counts["passed"] + counts["failed"]
        report = {
            "benchmark": NAME, "environment": "native", "dataset_version": VERSION,
            "dataset_revision": REVISION, "dataset_size": 66, "provider": manifest.model_profile.provider,
            "model": manifest.model_profile.model_name, "selected": len(rows), "graded": graded, **counts,
            "pass_rate": counts["passed"] / graded if graded else None,
            "coverage": graded / 66, "tasks": rows,
        }
        write_json(out / "native-report.json", report)
    print(f"Native results: {counts['passed']}/{graded} passed, {graded}/66 coverage. {out / 'native-report.json'}")
    return 0
