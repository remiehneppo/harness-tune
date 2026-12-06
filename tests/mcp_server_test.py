"""Unit tests for the stdio Harness Evolution MCP Server (8 tools + 5 resources)."""

import io
import json
import tempfile
import unittest
from pathlib import Path

from harness_tune.core.manifest import HarnessManifest, ModelProfile
from harness_tune.mcp.server import HarnessEvolutionMcpServer


class TestHarnessEvolutionMcpServer(unittest.TestCase):
    def _call(self, server: HarnessEvolutionMcpServer, msg_id: int, method: str, params=None):
        resp = server.handle_message(
            {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}}
        )
        self.assertIsNotNone(resp)
        return resp

    def _call_tool(self, server: HarnessEvolutionMcpServer, msg_id: int, name: str, arguments: dict):
        resp = self._call(server, msg_id, "tools/call", {"name": name, "arguments": arguments})
        self.assertNotIn("error", resp, resp)
        result = resp["result"]
        self.assertFalse(result["isError"], result["content"][0]["text"])
        return result["structuredContent"]

    def test_mcp_protocol_8_tools_and_5_resources_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_dir = root / "harness"
            (h_dir / "configs").mkdir(parents=True)
            (h_dir / "prompts").mkdir()
            (h_dir / "secrets").mkdir()
            (h_dir / "configs" / "runtime.yaml").write_text("max_steps: 10\n", encoding="utf-8")
            (h_dir / "configs" / "tools.yaml").write_text("use_default_tools: true\n", encoding="utf-8")
            (h_dir / "configs" / "verification.yaml").write_text("non_regression_margin: 0.0\n", encoding="utf-8")
            (h_dir / "prompts" / "system.md").write_text("Minimal prompt.\n", encoding="utf-8")
            (h_dir / "secrets" / "api.key").write_text("TOP_SECRET_VALUE", encoding="utf-8")

            manifest = HarnessManifest(
                harness_id="mcp_demo",
                version="1.0.0",
                model_profile=ModelProfile("local", "arex-2"),
                surfaces={
                    "system_prompt": "prompts/system.md",
                    "runtime_policy": "configs/runtime.yaml",
                    "tool_policy": "configs/tools.yaml",
                    "verification_policy": "configs/verification.yaml",
                },
                base_dir=h_dir,
            )
            manifest_path = h_dir / "configs" / "harness.manifest.json"
            manifest.save(manifest_path)

            dataset = root / "tasks.json"
            dataset.write_text(
                json.dumps(
                    [
                        {
                            "task_id": "in_dep",
                            "instruction": "Solve task with dependency checks",
                            "verification_script": "test -f solution.py",
                            "metadata": {"split": "held_in"},
                        },
                        {
                            "task_id": "out_dep",
                            "instruction": "Solve task with dependency checks",
                            "verification_script": "test -f solution.py",
                            "metadata": {"split": "held_out"},
                        },
                    ]
                ),
                encoding="utf-8",
            )

            server = HarnessEvolutionMcpServer(root / "mcp_state")

            init = self._call(server, 1, "initialize")
            self.assertEqual(init["result"]["serverInfo"]["name"], "harness-tune-mcp")
            tools = self._call(server, 2, "tools/list")["result"]["tools"]
            self.assertEqual(
                {t["name"] for t in tools},
                {
                    "trace.submit",
                    "failures.mine",
                    "candidate.propose",
                    "candidate.materialize",
                    "benchmark.run",
                    "candidate.compare",
                    "candidate.promote",
                    "candidate.rollback",
                },
            )
            templates = self._call(server, 3, "resources/templates/list")["result"]["resourceTemplates"]
            self.assertEqual(len(templates), 5)

            # 1. benchmark.run on baseline
            base_eval = self._call_tool(
                server,
                4,
                "benchmark.run",
                {
                    "manifest_path": str(manifest_path),
                    "benchmark": "terminal_bench",
                    "agent_mode": "simulated",
                    "dataset_path": str(dataset),
                    "experiment_id": "exp_base",
                },
            )
            self.assertEqual(base_eval["metrics_in"]["pass_rate"], 0.0)

            # 2. trace.submit + failures.mine
            submitted = self._call_tool(
                server,
                5,
                "trace.submit",
                {
                    "run_id": "submitted_run_1",
                    "traces": [
                        {
                            "task_id": "in_dep",
                            "harness_id": "mcp_demo",
                            "model_name": "arex-2",
                            "passed": False,
                            "steps": [
                                {
                                    "step_number": 1,
                                    "tool_calls": [
                                        {
                                            "tool_name": "bash",
                                            "arguments": {},
                                            "output": "bash: uninstalled_tool: command not found",
                                            "status": "error",
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(submitted["resource_uri"], "trace://submitted_run_1")

            mined = self._call_tool(server, 6, "failures.mine", {"run_ids": ["submitted_run_1"]})
            self.assertIn("failure://FC_MISSING_DEP", mined["resource_uris"])

            # 3. candidate.propose + candidate.materialize
            proposed = self._call_tool(
                server,
                7,
                "candidate.propose",
                {
                    "manifest_path": str(manifest_path),
                    "run_ids": ["submitted_run_1"],
                    "orchestrator": "heuristic",
                },
            )
            self.assertGreaterEqual(len(proposed["candidates"]), 1)
            cand_obj = proposed["candidates"][0]

            mat = self._call_tool(
                server,
                8,
                "candidate.materialize",
                {"manifest_path": str(manifest_path), "candidate": cand_obj},
            )
            self.assertTrue(mat["resource_uri"].startswith("harness://"))

            # 4. benchmark.run on candidate + candidate.compare
            cand_eval = self._call_tool(
                server,
                9,
                "benchmark.run",
                {
                    "manifest_path": mat["manifest_path"],
                    "benchmark": "terminal_bench",
                    "agent_mode": "simulated",
                    "dataset_path": str(dataset),
                    "experiment_id": "exp_cand",
                },
            )
            self.assertEqual(cand_eval["metrics_in"]["pass_rate"], 1.0)
            self.assertEqual(cand_eval["metrics_ho"]["pass_rate"], 1.0)

            cmp_res = self._call_tool(
                server,
                10,
                "candidate.compare",
                {
                    "baseline_experiment_id": "exp_base",
                    "candidate_experiment_id": "exp_cand",
                    "bootstrap_resamples": 200,
                },
            )
            self.assertTrue(cmp_res["accepted"])
            self.assertEqual(cmp_res["bootstrap_held_out"]["n_paired"], 1)

            # 5. promote baseline first so rollback has parent, then promote candidate, then rollback
            self._call_tool(
                server,
                11,
                "candidate.promote",
                {"harness_id": "mcp_demo", "version": "1.0.0"},
            )
            promo = self._call_tool(
                server,
                12,
                "candidate.promote",
                {
                    "harness_id": mat["harness_id"],
                    "version": mat["version"],
                    "baseline_experiment_id": "exp_base",
                    "candidate_experiment_id": "exp_cand",
                    "parent_version": "1.0.0",
                },
            )
            self.assertTrue(promo["promoted"])

            # Verify all 5 resources are readable and secrets are excluded
            for uri in (
                mat["resource_uri"],
                "trace://submitted_run_1",
                "eval://exp_cand",
                "failure://FC_MISSING_DEP",
                f"lineage://{mat['harness_id']}",
            ):
                read_resp = self._call(server, 13, "resources/read", {"uri": uri})
                text = read_resp["result"]["contents"][0]["text"]
                self.assertNotIn("TOP_SECRET_VALUE", text)

            rb = self._call_tool(
                server,
                14,
                "candidate.rollback",
                {"harness_id": mat["harness_id"]},
            )
            self.assertEqual(rb["restored_version"], "1.0.0")
            self.assertEqual(rb["rolled_back_version"], mat["version"])

            # Path traversal / invalid URI rejection
            bad_read = self._call(server, 15, "resources/read", {"uri": "trace://../secret"})
            self.assertIn("error", bad_read)

            # Stdio transport round-trip
            stdin = io.StringIO(
                json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}) + "\n"
                + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            )
            stdout = io.StringIO()
            server.serve_stdio(stdin=stdin, stdout=stdout)
            lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
            self.assertEqual(lines, [{"jsonrpc": "2.0", "id": 99, "result": {}}])


if __name__ == "__main__":
    unittest.main()
