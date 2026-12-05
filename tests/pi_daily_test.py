import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness_tune.agents.base import CandidateEvaluationError
from harness_tune.agents.pi_daily import (
    DailyPiAgent, DailyProfileParityError, _read_daily_settings, load_mcp_selection,
)
from harness_tune.benchmarks.base import BenchmarkTask
from harness_tune.benchmarks.pi_daily import DailyPiBenchmark
from harness_tune.core.manifest import HarnessManifest, ModelProfile
from harness_tune.core.proposer import DeclarativePatch, HarnessCandidate


class DailyPiTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_json(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data))
        return path

    def test_model_is_selected_from_active_settings_and_credentials_are_removed(self):
        self.write_json("settings.json", {
            "defaultProvider": "local", "defaultModel": "chosen",
            "defaultThinkingLevel": "medium", "packages": ["npm:some-extension"],
            "lastChangelogVersion": "1.6.1",
        })
        self.write_json("models.json", {"providers": {
            "cloud": {"apiKey": "private"},
            "local": {
                "baseUrl": "http://127.0.0.1:8080/v1", "api": "openai-completions",
                "apiKey": "local-unused",
                "models": [{"id": "other"}, {"id": "chosen", "contextWindow": 32768}],
            },
        }})
        settings, models = _read_daily_settings(self.root)
        self.assertEqual(settings["packages"], ["npm:some-extension"])
        self.assertEqual(settings["defaultThinkingLevel"], "medium")
        self.assertNotIn("lastChangelogVersion", settings)
        self.assertNotIn("private", json.dumps(models))
        self.assertEqual(models["providers"]["local"]["models"], [{"id": "chosen", "contextWindow": 32768}])

    def test_source_behavior_changes_fail_parity_without_exposing_values(self):
        settings = {"defaultProvider": "local", "defaultModel": "chosen", "defaultThinkingLevel": "medium"}
        model = {"id": "chosen"}
        provider = {"baseUrl": "http://127.0.0.1:8080/v1", "models": [model]}
        for setting, model_fields, provider_fields, expected in (
            ({"shellCommandPrefix": "sensitive"}, {}, {}, "shellCommandPrefix"),
            ({}, {"headers": {"Authorization": "sensitive"}}, {}, "headers"),
            ({}, {}, {"headers": {"Authorization": "sensitive"}}, "headers"),
            ({}, {}, {"apiKey": "sensitive"}, "apiKey"),
        ):
            with self.subTest(field=expected):
                self.write_json("settings.json", {**settings, **setting})
                self.write_json("models.json", {"providers": {"local": {
                    **provider, **provider_fields, "models": [{**model, **model_fields}],
                }}})
                with self.assertRaisesRegex(DailyProfileParityError, expected) as exc:
                    _read_daily_settings(self.root)
                self.assertNotIn("sensitive", str(exc.exception))

    def test_resolves_active_pi_launcher_and_freezes_install(self):
        profile = self.root / ".pi/agent"
        package = profile / "install/releases/1.6.1/node_modules/@earendil-works/pi-coding-agent"
        (package / "dist").mkdir(parents=True)
        (package / "dist/index.js").touch()
        (profile / "install/current-version").write_text("1.6.1\n")
        launcher = profile / "bin/pi"
        launcher.parent.mkdir()
        launcher.write_text("#!/bin/sh\n")
        node = self.root / "node"
        node.write_text("node fixture")
        (profile / "settings.json").write_text(json.dumps({
            "defaultProvider": "local", "defaultModel": "current", "defaultThinkingLevel": "medium",
        }))
        (profile / "models.json").write_text(json.dumps({"providers": {"local": {
            "baseUrl": "http://127.0.0.1:8080/v1",
            "models": [{"id": "current"}],
        }}}))
        (profile / "auth.json").write_text("do not copy")
        (profile / "trust.json").write_text("do not copy")
        (profile / "sessions").mkdir()
        root = self.root / "evaluation"
        root.mkdir()
        manifest = HarnessManifest("fixture", "1", ModelProfile("old", "old"), {})
        with patch("harness_tune.agents.pi_daily.Path.home", return_value=self.root), \
             patch("harness_tune.agents.pi_daily.os.environ", {}), \
             patch("harness_tune.agents.pi_daily.shutil.which",
                   side_effect=lambda executable, **_: str({"pi": launcher, "node": node}.get(executable, "/usr/bin/bwrap"))), \
             patch("harness_tune.agents.pi_daily.subprocess.check_output", return_value="1.6.1\n") as version:
            agent = DailyPiAgent(manifest, root)
        self.assertEqual(version.call_args.args[0], [str(launcher), "--version"])
        self.assertEqual(agent.version, "1.6.1")
        self.assertEqual(agent.model["model_name"], "current")
        self.assertTrue((root / "runtime/release/node_modules/@earendil-works/pi-coding-agent/dist/index.js").is_file())
        self.assertEqual({file.name for file in agent.profile.iterdir()}, {"bin", "models.json", "settings.json", "mcp.json"})

    def test_mcp_config_is_hidden_by_default_and_requires_exact_readonly_selection(self):
        self.assertEqual(load_mcp_selection(None)[1], [])
        server = {"url": "https://example.test/mcp", "read_only": True, "tools": ["find-item"]}
        path = self.write_json("mcp.json", {"servers": {"my-server": server}})
        config, tools = load_mcp_selection(path)
        self.assertFalse(config["autoEnableCodemode"])
        self.assertEqual(config["mcpServers"]["my-server"]["exposure"], "hidden")
        self.assertEqual(config["mcpServers"]["my-server"]["toolExposure"], {"find-item": "direct"})
        self.assertEqual(tools, ["mcp__my_server__find_item"])
        for change in ({"read_only": False}, {"tools": ["*"]}, {"url": "https://user:secret@example.test"}):
            with self.subTest(change=change):
                self.write_json("mcp.json", {"servers": {"my-server": {**server, **change}}})
                with self.assertRaises(ValueError):
                    load_mcp_selection(path)

    def test_candidate_preserves_daily_prompt_discovery_order_and_tool_defaults(self):
        agent = DailyPiAgent.__new__(DailyPiAgent)
        agent.root = self.root
        agent.source = self.root / "original"
        agent.profile = self.root / "profile"
        agent.profile.mkdir()
        (agent.profile / "APPEND_SYSTEM.md").touch()
        agent.home = self.root
        agent.resources = {}
        agent.install = self.root / "dist"
        agent.launcher = self.root / "pi"
        agent.mcp_names = []
        agent.provider = "local"
        agent.thinking_level = "medium"
        agent.model = {"model_name": "current"}
        with patch.object(agent, "sandbox", return_value=["bwrap"]):
            baseline = agent._command(self.root, "task")
            candidate = agent._command(self.root, "task", prompt_file=self.root / "candidate.md", tools=["read"])
        self.assertNotIn("--system-prompt", candidate)
        self.assertNotIn("--append-system-prompt", baseline)
        self.assertNotIn("--no-context-files", candidate)
        self.assertNotIn("--no-skills", candidate)
        self.assertNotIn("--no-extensions", candidate)
        self.assertNotIn("--tools", baseline)
        append_indexes = [i + 1 for i, arg in enumerate(candidate) if arg == "--append-system-prompt"]
        self.assertEqual([candidate[i] for i in append_indexes], [
            str(agent.source / "APPEND_SYSTEM.md"), "/evaluation/candidate-append.md",
        ])
        self.assertEqual(candidate[candidate.index("--tools") + 1], "read")

    def test_candidate_rejects_frozen_surface_and_undeclared_skill(self):
        agent = DailyPiAgent.__new__(DailyPiAgent)
        agent._skill_entries = ["skills/chosen/SKILL.md"]
        candidate = HarnessCandidate("candidate", "current", "hypothesis", "fixture", [], "gain")
        allowed = DeclarativePatch("skills", "skills/chosen/SKILL.md", "append_content", "", "new guidance")
        candidate.patches = [allowed]
        agent.validate_patches(candidate)
        for surface, target, operation in (
            ("runtime_policy", "runtime.yaml", "replace_key"),
            ("verification_policy", "verify.yaml", "replace_key"),
            ("skills", "skills/chosen/helper.py", "replace_content"),
            ("system_prompt", "append.md", "replace_content"),
        ):
            candidate.patches = [DeclarativePatch(surface, target, operation, "", "value")]
            with self.subTest(surface=surface, target=target), self.assertRaises(ValueError):
                agent.validate_patches(candidate)

    def test_candidate_tool_must_be_available_on_every_fixture(self):
        tools = self.root / "tools.yaml"
        tools.write_text("use_default_tools: true\n")
        baseline = HarnessManifest(
            "baseline", "1", ModelProfile("local", "current"),
            {"tool_policy": "tools.yaml"}, base_dir=self.root,
        )
        agent = DailyPiAgent.__new__(DailyPiAgent)
        agent._baseline = baseline.evaluation_identity()
        agent.model = baseline.model_profile.to_dict()
        agent._prompt = ""
        agent._tools = agent._read_tools(baseline)
        agent._skills = agent._skill_targets = {}
        agent.identity = {"runtime": {
            "first": {"available_tools": ["read", "fixture_only"]},
            "second": {"available_tools": ["read", "write"]},
        }}
        candidate_root = self.root / "candidate"
        candidate_root.mkdir()
        candidate = HarnessManifest(
            "candidate", "1", baseline.model_profile, baseline.surfaces, base_dir=candidate_root,
        )
        candidate_tools = candidate_root / "tools.yaml"
        candidate_tools.write_text("core_tools: [read, fixture_only]\n")
        with self.assertRaisesRegex(CandidateEvaluationError, "fixture_only"):
            agent.validate_candidate(candidate)
        candidate_tools.write_text("core_tools: [read]\n")
        self.assertEqual(agent.validate_candidate(candidate)[1], ["read"])

    def test_profile_fixture_and_verifier_changes_invalidate_baseline(self):
        benchmark = DailyPiBenchmark(
            tasks_file=None, timeout_sec=20, root=self.root, report_dir=self.root,
        )
        task = BenchmarkTask("id", "fixture", "task", verification_script="test -f result")
        benchmark.fixture_identities[task.task_id] = {"fixture.txt": "original"}
        agent = DailyPiAgent.__new__(DailyPiAgent)
        agent.identity = {"profile": "before"}
        manifest = HarnessManifest("daily", "1", ModelProfile("local", "current"), {})
        before = benchmark.evaluation_identity(agent, manifest, [task])
        agent.identity["profile"] = "after"
        self.assertNotEqual(before, benchmark.evaluation_identity(agent, manifest, [task]))
        agent.identity["profile"] = "before"
        benchmark.fixture_identities[task.task_id]["fixture.txt"] = "changed"
        self.assertNotEqual(before, benchmark.evaluation_identity(agent, manifest, [task]))
        benchmark.fixture_identities[task.task_id]["fixture.txt"] = "original"
        task.verification_script = "test -s result"
        self.assertNotEqual(before, benchmark.evaluation_identity(agent, manifest, [task]))
