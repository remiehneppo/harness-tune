"""Unit tests for upgraded SWEBenchAdapter (dataset loading, git checkout, predictions, test_patch)."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from harness_tune.agents.base import AbstractCodingAgent
from harness_tune.benchmarks.swe_bench import SWEBenchAdapter
from harness_tune.core.manifest import HarnessManifest, ModelProfile
from harness_tune.core.trace import ExecutionTrace


class _GitFixingAgent(AbstractCodingAgent):
    def run_task(self, task_id, instruction, workspace_dir, harness, timeout_sec=120):
        ws = Path(workspace_dir)
        (ws / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        return ExecutionTrace(task_id=task_id, harness_id=harness.harness_id, model_name="arex-2", passed=True)


class TestSWEBenchAdapter(unittest.TestCase):
    def test_loads_jsonl_dataset_and_checks_out_git_base_commit_with_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repos_dir = root / "repos"
            repo = repos_dir / "org__demo"
            repo.mkdir(parents=True)

            def _git(*args, input_text=None):
                return subprocess.run(
                    ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
                    input=input_text,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )

            _git("init")
            (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            (repo / "test_calc.py").write_text(
                "import unittest\nfrom calc import add\n\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self):\n"
                "        self.assertEqual(add(1, 0), 1)\n",
                encoding="utf-8",
            )
            _git("add", "calc.py", "test_calc.py")
            _git("commit", "-m", "base buggy commit")
            base_commit = _git("rev-parse", "HEAD").stdout.strip()

            # Generate a real unified test_patch using git diff, then reset to base_commit
            (repo / "test_calc.py").write_text(
                "import unittest\nfrom calc import add\n\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self):\n"
                "        self.assertEqual(add(1, 0), 1)\n\n"
                "    def test_add(self):\n"
                "        self.assertEqual(add(2, 3), 5)\n",
                encoding="utf-8",
            )
            test_patch = _git("diff", "test_calc.py").stdout
            _git("checkout", "--", "test_calc.py")

            # Make a later commit so checkout base_commit is proven
            (repo / "extra.txt").write_text("future\n", encoding="utf-8")
            _git("add", "extra.txt")
            _git("commit", "-m", "future commit")

            dataset = root / "swe.jsonl"
            records = [
                {
                    "instance_id": "org__demo-1",
                    "repo": "org/demo",
                    "base_commit": base_commit,
                    "problem_statement": "Fix add() in calc.py.",
                    "hints_text": "Return a + b.",
                    "test_patch": test_patch,
                    "FAIL_TO_PASS": json.dumps(["test_calc.T.test_add"]),
                    "PASS_TO_PASS": json.dumps(["test_calc.T.test_ok"]),
                    "split": "held_in",
                },
                {
                    "instance_id": "org__demo-2",
                    "repo": "org/demo",
                    "base_commit": base_commit,
                    "problem_statement": "Ignored by task_ids filter",
                    "split": "held_out",
                },
            ]
            dataset.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            adapter = SWEBenchAdapter(
                dataset_path=dataset,
                repos_dir=repos_dir,
                task_ids=["org__demo-1"],
                limit=1,
            )
            split = adapter.get_split()
            self.assertEqual([t.task_id for t in split.held_in], ["org__demo-1"])
            self.assertEqual(split.held_out, [])
            self.assertIn("Hints:", split.held_in[0].instruction)

            manifest = HarnessManifest("swe-h", "1.0.0", ModelProfile("local", "arex-2"), {})
            work = root / "work"
            traces = adapter.run_evaluation(_GitFixingAgent(), manifest, split.held_in, str(work))
            self.assertEqual(len(traces), 1)
            self.assertTrue(traces[0].passed, traces[0].verifier_output)
            self.assertEqual(traces[0].verifier_status, "passed")
            self.assertFalse((work / "run_org__demo-1" / "extra.txt").exists())

            preds = [json.loads(line) for line in (work / "predictions.jsonl").read_text().splitlines() if line.strip()]
            self.assertEqual(len(preds), 1)
            self.assertEqual(preds[0]["instance_id"], "org__demo-1")
            self.assertIn("return a + b", preds[0]["model_patch"])

    def test_security_validation_untracked_diff_and_node_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repos_dir = root / "repos"
            repos_dir.mkdir()
            adapter = SWEBenchAdapter(repos_dir=repos_dir)

            # Path traversal rejection in repo identifier
            from harness_tune.benchmarks.base import BenchmarkTask
            with self.assertRaises(ValueError):
                adapter._resolve_repo_source(BenchmarkTask("t1", "swe", "x", metadata={"repo": "../../etc"}))
            with self.assertRaises(ValueError):
                adapter._resolve_repo_source(BenchmarkTask("t2", "swe", "x", metadata={"repo": "-evil"}))

            # Leading '-' rejection in base_commit and test targets
            evil_repo = repos_dir / "org__evil"
            (evil_repo / ".git").mkdir(parents=True)
            git_ws = root / "git_ws"
            with self.assertRaises(ValueError):
                adapter._prepare_workspace(
                    git_ws,
                    BenchmarkTask("t3", "swe", "x", metadata={"repo": "org/evil", "base_commit": "--upload-pack=x"}),
                )
            with self.assertRaises(ValueError):
                adapter._normalize_test_targets(["-k", "foo"], use_pytest=True)

            # Normalization for unittest
            norm = adapter._normalize_test_targets(
                ["tests/test_mod.py::Suite::test_a", "test_b (app.tests.Case)"], use_pytest=False
            )
            self.assertEqual(norm, ["tests.test_mod.Suite.test_a", "app.tests.Case.test_b"])

            # Untracked new file is captured in predictions.jsonl
            new_repo = root / "new_repo"
            new_repo.mkdir()
            subprocess.run(["git", "-C", str(new_repo), "init"], check=True, stdout=subprocess.PIPE)
            (new_repo / "added_file.py").write_text("x = 1\n", encoding="utf-8")
            pred_file = root / "preds.jsonl"
            adapter._capture_prediction(
                new_repo,
                BenchmarkTask("new_1", "swe", "x"),
                HarnessManifest("swe-h", "1.0.0", ModelProfile("local", "arex-2"), {}),
                pred_file,
            )
            rec = json.loads(pred_file.read_text(encoding="utf-8").strip())
            self.assertIn("added_file.py", rec["model_patch"])
            self.assertIn("+x = 1", rec["model_patch"])


if __name__ == "__main__":
    unittest.main()
