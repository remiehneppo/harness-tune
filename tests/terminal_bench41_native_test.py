import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from harness_tune.benchmarks import terminal_bench41_native as native


class TerminalBench41NativeTest(unittest.TestCase):
    def test_inventory_and_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pins = json.loads(Path(native.__file__).with_name("terminal_bench41_inventory.json").read_text())
            for name in pins:
                (root / name).mkdir()
                (root / name / "task.toml").touch()
            self.assertEqual(len(native.inventory(root)), 66)
            self.assertEqual([p.name for p, _ in native.inventory(root, ["cad-model", "cad-model"], 1)],
                             ["cad-model"])
            with self.assertRaisesRegex(ValueError, "Unknown task"):
                native.inventory(root, ["unknown"])
            (root / "cad-model" / "task.toml").unlink()
            with self.assertRaisesRegex(ValueError, "missing=.*cad-model"):
                native.inventory(root)

    @patch.object(native.shutil, "which", return_value=None)
    def test_cuda_requires_runtime(self, which):
        reason = native.task_block(Path("gpu-task"), {"environment": {"gpus": 1}})
        self.assertIn("nvidia-smi is unavailable", reason)
        which.assert_called_once_with("nvidia-smi")

    def test_worker_uid_requirement_blocks_before_build(self):
        self.assertIn("separate worker UID", native.task_block(Path("embedding-drift-monitor"), {}))

    @patch.object(native.platform, "machine", return_value="x86_64")
    @patch.object(native.platform, "system", return_value="Linux")
    @patch.object(native.shutil, "disk_usage", return_value=SimpleNamespace(free=0))
    @patch.object(native, "run")
    def test_low_disk_precedes_subprocesses(self, run, *_):
        with self.assertRaisesRegex(native.Blocked, "Insufficient storage"):
            native.host_preflight(Path("/work"), Path("/cache"), {"environment": {"storage_mb": 1024}})
        run.assert_not_called()

    @patch.object(native, "resolve_dataset")
    @patch.object(native, "inventory")
    @patch.object(native, "run_task")
    def test_build_error_does_not_stop_inventory(self, run_task, inventory, _):
        inventory.return_value = [(Path("first"), {}), (Path("second"), {})]
        run_task.side_effect = [RuntimeError("build failed"), {"status": "passed", "identity": "a"}]
        with tempfile.TemporaryDirectory() as temp, patch.dict(native.os.environ, {"XDG_CACHE_HOME": temp}):
            args = SimpleNamespace(output_dir=temp, dataset_path=None, task_ids=None, limit=None, timeout=1)
            manifest = SimpleNamespace(model_profile=SimpleNamespace(provider="local", model_name="model"))
            checkpoints = Path(temp) / "native-checkpoints"
            checkpoints.mkdir()
            (checkpoints / "first.json").write_text("null")
            native.evaluate(args, manifest, Mock())
            self.assertEqual(run_task.call_args_list[0].args[-1], {})
            report = json.loads((Path(temp) / "native-report.json").read_text())
            self.assertEqual([row["task_id"] for row in report["tasks"]], ["first", "second"])
            self.assertEqual(report["infrastructure_error"], 1)
            self.assertEqual(report["coverage"], 1 / 66)
            self.assertEqual(report["pass_rate"], 1)


    def test_checkpoint_is_bound_to_model_and_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = root / "cad-model"
            task.mkdir()
            (task / "task.toml").write_text(
                '[environment]\nstorage_mb = 1\n[verifier]\nenvironment_mode = "separate"\n'
            )
            status = root / "var/lib/dpkg/status"
            status.parent.mkdir(parents=True)
            status.write_text("first package set")
            node = root / "node"
            node.touch()
            agent = Mock(thinking_level="off")
            agent.resolve_host_pi_bundle.return_value = node, root
            profile = SimpleNamespace(provider="local", model_name="first-model")
            manifest = Mock(model_profile=profile)
            manifest.evaluation_identity.side_effect = lambda: {"model": profile.model_name}
            endpoint = Mock(url="http://localhost/v1", compat={}, api="openai-completions",
                            modalities=("text", "image"))
            original_digest = native.digest_tree
            with patch.multiple(
                native, host_preflight=Mock(), digest_tree=Mock(
                    side_effect=lambda path, **kwargs: "digest" if path == task else original_digest(path, **kwargs)
                ),
                base_root=Mock(return_value=root), run=Mock(return_value="version"),
                python_runtime=Mock(return_value=(root, "python3")),
                prepare_workspace=Mock(), install_dependencies=Mock(), verify=Mock(return_value=1),
            ), patch.object(native.Endpoint, "from_pi", return_value=endpoint), patch.object(
                native, "run_pi", return_value={}
            ) as run_pi:
                def trial(previous):
                    return native.run_task(task, {"digest": "digest"}, agent, manifest, root, root, 10, previous)

                first = trial({})
                self.assertEqual(first["status"], "passed")
                self.assertTrue(trial(first)["reused"])
                self.assertEqual(run_pi.call_count, 1)

                profile.model_name = "second-model"
                second = trial(first)
                self.assertNotEqual(second["identity"], first["identity"])
                self.assertEqual(run_pi.call_count, 2)

                (status.parent / "runtime.conf").write_text("modified runtime")
                third = trial(second)
                self.assertNotEqual(third["identity"], second["identity"])
                self.assertEqual(run_pi.call_count, 3)


    def test_unreachable_provider_precedes_environment_build(self):
        with tempfile.TemporaryDirectory() as directory:
            task = Path(directory) / "sound-change-cascade"
            task.mkdir()
            (task / "task.toml").write_text('[environment]\n[verifier]\nenvironment_mode = "separate"\n')
            endpoint = Mock()
            endpoint.probe.side_effect = OSError("unreachable")
            manifest = SimpleNamespace(model_profile=SimpleNamespace(provider="custom", model_name="model"))
            with patch.object(native, "host_preflight"), patch.object(
                native.Endpoint, "from_pi", return_value=endpoint
            ), patch.object(native, "python_runtime") as python_runtime, patch.object(native, "base_root") as base_root:
                with self.assertRaisesRegex(native.Blocked, "unreachable"):
                    native.run_task(task, {"digest": native.digest_tree(task)}, Mock(), manifest, task, task, 10, {})
                python_runtime.assert_not_called()
                base_root.assert_not_called()

    def test_google_credentials_and_configured_model_modalities(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            with patch.object(Path, "home", return_value=home), patch.dict(
                native.os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True
            ):
                endpoint = native.Endpoint.from_pi("google", "gemini")
                self.assertIn("generativelanguage.googleapis.com", endpoint.url)
                self.assertEqual(endpoint.key, "test-key")
                self.assertEqual(endpoint.modalities, ("text", "image"))
                config = home / ".pi/agent/models.json"
                config.parent.mkdir(parents=True)
                config.write_text(json.dumps({"providers": {"custom": {
                    "baseUrl": "http://localhost/v1", "models": [{"id": "vision", "input": ["text", "image"]}]
                }}}))
                self.assertEqual(native.Endpoint.from_pi("custom", "vision").modalities, ("text", "image"))
                self.assertEqual(native.Endpoint.from_pi("custom", "other").modalities, ("text",))

    def test_local_dataset_checks_blocked_task_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_module = root / "runner.py"
            task = root / "blocked"
            task.mkdir()
            metadata = task / "task.toml"
            metadata.write_text("[environment]")
            pins = root / "terminal_bench41_inventory.json"
            pins.write_text(json.dumps({"blocked": {"digest": native.digest_tree(task)}}))
            with patch.object(native, "__file__", str(fake_module)):
                native.inventory(root, verify_all=True)
                metadata.write_text("[environment]\ngpus = 1")
                with self.assertRaisesRegex(ValueError, "differs.*blocked"):
                    native.inventory(root, verify_all=True)
