"""Exercise benchmark review, proposal synthesis and approved scoring through the CLI."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness_tune import cli
from harness_tune.benchmarks.terminal_bench import TerminalBenchAdapter
from harness_tune.core.benchmark_review import evidence_from_traces, read_json
from harness_tune.benchmarks.terminal_bench2_docker import TerminalBench2DockerAdapter
from harness_tune.core.trace import ExecutionTrace
from harness_tune.core.manifest import HarnessManifest
from harness_tune.core.review_proposals import read_review, validate_candidate


class BenchmarkReviewTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        harness = self.root / "harness"
        harness.mkdir()
        self.prompt = harness / "prompt.md"
        self.prompt.write_text("General prompt.\n")
        self.manifest = harness / "harness.manifest.json"
        self.manifest.write_text(json.dumps({
            "harness_id": "sample", "model_profile": {"model_name": "sample-model", "provider": "local"},
            "surfaces": {"system_prompt": "prompt.md", "verification_policy": "verification.yaml"},
        }))
        self.dataset = self.root / "dataset.json"
        self.dataset.write_text(json.dumps([
            {
                "task_id": name, "instruction": "Solve task with dependency checks FIXTURE_MARKER",
                "setup_files": {"note.txt": "FIXTURE_MARKER"},
                "verification_script": "test -f solution.py",
                "metadata": {"split": split},
            }
            for name, split in (("in_task", "held_in"), ("HELD_OUT_MARKER", "held_out"),
                                ("AUDIT_MARKER", "untouched_audit"))
        ]))
        self.options = ["--manifest", str(self.manifest), "--benchmark", "terminal_bench",
                        "--dataset-path", str(self.dataset), "--agent-mode", "simulated"]
        self.prompts = []
        self.failure = False
        self.bad_patch = False
        client = patch.object(cli.AgyCliClient, "generate", side_effect=self.agy_response)
        self.addCleanup(client.stop)
        client.start()

    def agy_response(self, prompt):
        self.prompts.append(prompt)
        for marker in ("HELD_OUT_MARKER", "AUDIT_MARKER", "FIXTURE_MARKER", "STDOUT_MARKER",
                       "ARGUMENT_MARKER"):
            self.assertNotIn(marker, prompt)
        if self.failure:
            raise RuntimeError("mock agy failure")
        data = json.loads(prompt.split("\n")[-1])
        if "reviews" not in data:
            self.assertEqual(data["evidence"][0]["task_id"], "in_task")
            return SimpleNamespace(text=json.dumps({
                "findings": [{
                    "axis": "Spec", "severity": "medium", "category": "prompt",
                    "task_ids": ["in_task"], "observation": "NARRATIVE_MARKER", "impact": "Verifier failed.",
                }], "limitations": [],
            }))
        self.assertEqual(len(data["reviews"]), 2)
        self.assertTrue(all(review["findings"][0]["observation"] == "NARRATIVE_MARKER"
                            and review["findings"][0]["impact"] == "Verifier failed."
                            for review in data["reviews"]))
        findings = [review["findings"][0]["id"] for review in data["reviews"]]
        self.assertTrue(all(review["evidence"][0]["task_id"] == "in_task" for review in data["reviews"]))
        return SimpleNamespace(text=json.dumps({
            "proposals": [
                {
                    "candidate": {
                        "candidate_id": name, "target_model": "sample-model", "hypothesis": "Check dependencies.",
                        "evidence_cluster": "prompt", "expected_gain": "Better verifier outcomes",
                        "regression_risk": "May affect other tasks",
                        "patches": [{
                            "surface": "system_prompt", "target_file": "secrets/secret" if self.bad_patch else "prompt.md",
                            "operation": "append_content", "path": "", "value": f"Verify tool dependencies. Environment Discipline {name}",
                        }],
                    },
                    "findings": findings, "change": "Append dependency guidance.",
                    "verification": "Run both full splits and compare verifier outcomes.",
                }
                for name in ("regresses", "incomplete", "improves")
            ],
        }))

    def run_cli(self, command, *args):
        with patch.object(sys, "argv", ["harness-tune", command, *map(str, args)]):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
                status = cli.main()
        return status, stderr.getvalue()

    def benchmark(self, output, *args):
        return self.run_cli("benchmark", *self.options, "--output-dir", output, *args)

    def propose(self, output, *reviews):
        args = [arg for review in reviews for arg in ("--review", review / "review.md")]
        return self.run_cli("propose-from-reviews", "--manifest", self.manifest, "--output-dir", output, *args)

    def test_review_to_approved_scoring(self):
        first, second, audit, proposals, scoring = (
            self.root / name for name in ("first", "second", "audit", "proposals", "scoring")
        )
        self.assertEqual(self.benchmark(first, "--review"), (0, ""))
        self.assertIn("Assess each axis independently", self.prompts[-1])
        self.assertIn("baseline_traces.json", (first / "AGENTS.md").read_text())
        self.assertEqual(self.benchmark(audit, "--audit"), (0, ""))
        self.assertIn("audit_traces.json", (audit / "AGENTS.md").read_text())
        self.assertEqual(self.run_cli("review", "--output-dir", audit)[0], 1)
        with self.assertRaises(SystemExit):
            self.benchmark(audit, "--audit", "--review")

        self.failure = True
        code, error = self.benchmark(second, "--review")
        self.assertEqual(code, 1)
        self.assertIn("Benchmark saved", error)
        self.assertTrue((second / "summary.json").exists())
        self.assertFalse((second / "review.md").exists())
        self.failure = False
        (second / "AGENTS.md").write_text("User guidance")
        self.assertEqual(self.benchmark(second), (0, ""))
        self.assertEqual((second / "AGENTS.md").read_text(), "User guidance")
        raw = read_json(second / "baseline_traces.json")
        raw["held_in"][0]["steps"] = [{
            "thought": "FIXTURE_MARKER",
            "tool_calls": [{"tool_name": "read", "status": "error", "output": "STDOUT_MARKER",
                            "arguments": {"path": "ARGUMENT_MARKER"}}],
        }]
        raw["held_in"][0]["verifier_output"] = "STDOUT_MARKER"
        raw["held_in"][0]["error_summary"] = "STDOUT_MARKER"
        raw["metrics_ho"]["marker"] = "HELD_OUT_MARKER"
        (second / "audit_traces.json").write_text(json.dumps({"traces": ["AUDIT_MARKER"]}))
        # The ordinary benchmark is the current output in this mixed directory.
        (second / "summary.json").touch()
        (second / "baseline_traces.json").write_text(json.dumps(raw))
        skill = self.root / "SKILL.md"
        skill.write_text('---\nversion: "custom-1"\n---\nCustom review instructions.')
        self.assertEqual(self.run_cli("review", "--output-dir", second, "--review-skill", skill), (0, ""))
        self.assertIn("Custom review instructions", self.prompts[-1])
        self.assertIn('"name": "read"', self.prompts[-1])
        self.assertEqual(read_review(second / "review.md")["skill_version"], "custom-1")

        wrong_target = (second / "review.md").read_text()
        (second / "review.md").write_text(wrong_target.replace('"harness_id": "sample"', '"harness_id": "wrong"'))
        prompt_count = len(self.prompts)
        self.assertEqual(self.propose(proposals, first, second)[0], 1)
        self.assertEqual(len(self.prompts), prompt_count)
        (second / "review.md").write_text(wrong_target)
        self.bad_patch = True
        self.assertEqual(self.propose(proposals, first, second)[0], 1)
        self.assertFalse((proposals / "proposals.json").exists())
        self.bad_patch = False
        self.assertEqual(self.propose(proposals, first, first, second), (0, ""))
        bundle_path = proposals / "proposals.json"
        bundle = read_json(bundle_path)
        self.assertEqual(len(bundle["sources"]), 2)
        self.assertIn(bundle["proposals"][0]["findings"][0], (proposals / "proposals.md").read_text())
        self.assertEqual(self.prompt.read_text(), "General prompt.\n")

        original_eval = TerminalBenchAdapter.run_evaluation
        evaluations = []

        def evaluate(adapter, agent, harness, tasks, work_base_dir):
            traces = original_eval(adapter, agent, harness, tasks, work_base_dir)
            held_out = tasks[0].task_id == "HELD_OUT_MARKER"
            if held_out:
                for trace in traces:
                    trace.passed = not harness.harness_id.endswith("_regresses")
            evaluations.append((harness.harness_id, held_out))
            return [] if held_out and harness.harness_id.endswith("_incomplete") else traces

        prompt_count = len(self.prompts)
        with patch.object(TerminalBenchAdapter, "run_evaluation", evaluate):
            self.assertEqual(self.run_cli("optimize", *self.options, "--output-dir", scoring,
                                          "--proposals", bundle_path, "--rounds", "3", "--fast-screen"), (0, ""))
        self.assertEqual(len(self.prompts), prompt_count)
        self.assertEqual(len(evaluations), 8)
        report = read_json(scoring / "reports" / "summary.json")
        self.assertEqual(report["status"], "promoted")
        self.assertIn("Held-out regression", str(report))
        self.assertIn("does not match", str(report))
        self.assertIn("Environment Discipline improves", (scoring / "promoted_harness" / "prompt.md").read_text())
        self.prompt.write_text("Edited after approval.\n")
        code, error = self.run_cli("optimize", *self.options, "--output-dir", scoring, "--proposals", bundle_path)
        self.assertEqual(code, 1)
        self.assertIn("fingerprint", error)

    def test_legacy_output_can_be_reviewed(self):
        output = self.root / "legacy"
        self.assertEqual(self.benchmark(output), (0, ""))
        for name in ("summary.json", "baseline_traces.json"):
            path = output / name
            data = read_json(path)
            for key in ("run_id", "review_target", "expected_held_in"):
                data.pop(key, None)
            path.write_text(json.dumps(data))
        self.assertEqual(self.run_cli("review", "--output-dir", output), (0, ""))
        self.assertIsNone(read_review(output / "review.md")["target"]["fingerprint"])

    def test_daily_patch_constraints(self):
        raw_manifest = read_json(self.manifest)
        raw_manifest["surfaces"].update({"tool_policy": "tools.yaml", "skills": ["skills"]})
        self.manifest.write_text(json.dumps(raw_manifest))
        (self.manifest.parent / "tools.yaml").write_text("core_tools: [read]\n")
        manifest = HarnessManifest.load(self.manifest)
        candidate = {
            "candidate_id": "daily", "target_model": "sample-model", "hypothesis": "Check dependencies.",
            "evidence_cluster": "prompt", "expected_gain": "Better verifier outcomes", "regression_risk": "Low",
            "patches": [],
        }
        for surface, target, operation, path, value, error in (
            ("system_prompt", "prompt.md", "replace_content", "", "Replacement", "append_content"),
            ("skills", "skills/undeclared/SKILL.md", "append_content", "", "Instructions", "declared SKILL.md"),
            ("tool_policy", "tools.yaml", "replace_key", "other_setting", None, "only select tools"),
            ("tool_policy", "tools.yaml", "replace_key", "core_tools", ["mcp__other"], "non-MCP"),
        ):
            with self.subTest(surface=surface, operation=operation, path=path):
                candidate["patches"] = [{
                    "surface": surface, "target_file": target, "operation": operation,
                    "path": path, "value": value,
                }]
                with self.assertRaisesRegex(ValueError, error):
                    validate_candidate(manifest, candidate, daily=True)
        candidate["patches"][0]["value"] = ["read", "bash"]
        validate_candidate(manifest, candidate, daily=True)
        self.assertEqual((self.manifest.parent / "tools.yaml").read_text(), "core_tools: [read]\n")

    def test_immutable_prompt_sections_and_aliases(self):
        raw = read_json(self.manifest)
        raw["surfaces"]["system_prompt"] = {
            "path": "prompt.md", "immutable_sections": ["core_identity", "safety_rules"],
        }
        raw["surfaces"]["skills"] = ["prompt.md", "alias.yaml"]
        self.manifest.write_text(json.dumps(raw))
        original = "# Core identity\nIdentity\n## Safety rules\nSafety\n# Editable\nOld\n"
        self.prompt.write_text(original)
        (self.prompt.parent / "alias.yaml").symlink_to(self.prompt.name)
        manifest = HarnessManifest.load(self.manifest)
        candidate = {
            "candidate_id": "test", "target_model": "sample-model", "hypothesis": "Improve checks.",
            "evidence_cluster": "prompt", "expected_gain": "Better outcomes", "regression_risk": "Low",
        }
        for operation, path, value in (
            ("replace_content", "", "Changed"),
            ("delete_section", "Core identity", None),
            ("replace_section", "Safety rules", "Changed"),
            ("replace_content", "", f"```md\n{original}```\n"),
        ):
            candidate["patches"] = [{
                "surface": "system_prompt", "target_file": "prompt.md", "operation": operation,
                "path": path, "value": value,
            }]
            with self.subTest(operation=operation, path=path), self.assertRaisesRegex(
                PermissionError, "immutable prompt section"
            ):
                validate_candidate(manifest, candidate, daily=False)
        candidate["patches"][0].update(operation="replace_section", path="Editable", value="Updated")
        validate_candidate(manifest, candidate, daily=False)
        candidate["patches"][0].update(surface="skills", target_file="alias.yaml")
        with self.assertRaisesRegex(ValueError, "canonical path"):
            validate_candidate(manifest, candidate, daily=False)
        self.assertEqual(self.prompt.read_text(), original)

    def test_verifier_outcome_survives_tool_errors_and_legacy_diagnostics(self):
        trace = {
            "task_id": "in_task", "passed": False,
            "steps": [{"tool_calls": [{"tool_name": "read", "status": "error"}]}],
            "error_summary": "Execution error unrelated to verification.",
            "verifier_status": "failed",
        }
        for legacy_diagnostic in (None, "Verifier script failed: PRIVATE", "TB2 verifier failed: PRIVATE"):
            if legacy_diagnostic:
                trace.pop("verifier_status", None)
                trace["verifier_output"] = legacy_diagnostic
            evidence = evidence_from_traces([trace])[0]
            self.assertEqual(evidence["verifier_status"], "failed")
            self.assertEqual(evidence["error_group"], "verifier_failure")
            self.assertEqual(evidence["tools"], [{"name": "read", "status": "error"}])
            self.assertNotIn("PRIVATE", str(evidence))

    def test_checkpoint_replay_retains_review_run_identity(self):
        def evaluate(adapter, agent, harness, tasks, work_base_dir, checkpoint_file):
            traces = TerminalBench2DockerAdapter._load_checkpoint(checkpoint_file)
            for task in tasks:
                if task.task_id not in traces:
                    trace = ExecutionTrace(task.task_id, harness.harness_id, "sample-model", False)
                    TerminalBench2DockerAdapter._append_checkpoint(checkpoint_file, trace)
                    traces[task.task_id] = trace
            return [traces[task.task_id] for task in tasks]

        first, replay = self.root / "first", self.root / "replay"
        with patch.object(TerminalBenchAdapter, "run_evaluation", evaluate):
            self.assertEqual(self.benchmark(first, "--review"), (0, ""))
            replay.mkdir()
            checkpoint = replay / "checkpoint.jsonl"
            checkpoint.write_bytes((first / checkpoint.name).read_bytes())
            self.assertEqual(self.benchmark(replay, "--review"), (0, ""))
            run_id = read_review(first / "review.md")["run_id"]
            self.assertEqual(read_review(replay / "review.md")["run_id"], run_id)
            checkpoint.unlink()
            self.assertEqual(self.benchmark(replay, "--review"), (0, ""))
            self.assertNotEqual(read_review(replay / "review.md")["run_id"], run_id)
