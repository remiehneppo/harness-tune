# Harness Tuning & Optimization Tool

Harness Tuning & Optimization Framework cho AI Coding Agent dựa trên nghiên cứu thực nghiệm Self-Harness, Harness Evolution, Meta-Harness, Darwin Gödel Machine và Evo-Harness.

Hệ thống cho phép vận hành **Pi Coding Agent** (`pi`) trên thiết bị với model local (như **`arex-2`** qua `http://127.0.0.1:8080/v1`), chạy đánh giá trên cả bộ **Terminal-Bench 2.0 rút gọn (6 task)** lẫn **Full Official Terminal-Bench 2.0 (89 task Docker)** từ `laude-institute/terminal-bench-2`, gom cụm lỗi từ NDJSON execution traces, dùng **Gemini 3.8 Flash** (`gemini-3.8-flash-high`) qua **`agy` CLI** làm Orchestrator/Proposer sinh bản vá có kiểm soát (bounded declarative patches), kiểm định qua **Non-Regression Gate** ($\Delta p_{ho} \ge 0$) và xuất kết quả ra thư mục riêng biệt mà không ghi đè harness gốc.

---

## 1. Prerequisites & Pinned Runtimes

- **Python**: `>= 3.10`
- **PyYAML**: `>= 5.4`
- **Docker Engine**: cần khi chạy `terminal_bench_2_full` (89 task container chính thức)
- **Pi Coding Agent**: `pi` CLI (`~/.local/bin/pi` & `~/.pi/agent/install/releases/<version>`) cấu hình provider `local` / model `arex-2`
- **Antigravity CLI (`agy`)**: `~/.local/bin/agy` dùng cho orchestrator model `gemini-3.8-flash-high`

---

## 2. Architecture & Layout

```
.
├── harness_tune/                  # Core optimization package
│   ├── core/
│   │   ├── agy_client.py          # Wrapper gọi `agy` CLI (Gemini 3.8 Flash orchestrator)
│   │   ├── benchmark_review.py    # Benchmark review synthesis & output AGENTS.md guide
│   │   ├── failure_miner.py       # Failure pattern clustering & symptoms
│   │   ├── fault_localizer.py     # Differential fault localization & trace slicing
│   │   ├── io_utils.py            # Shared atomic I/O, hashing, and task-ID validation
│   │   ├── manifest.py            # HarnessManifest & typed surfaces validation
│   │   ├── patcher.py             # Isolated declarative patcher
│   │   ├── proposer.py            # Dedicated Proposer model integration
│   │   ├── registry.py            # Version lineage, Pareto archive & specialist branches
│   │   ├── regression_gate.py     # Statistical non-regression gate & paired bootstrap
│   │   ├── review_proposals.py    # Review-to-proposal bundle synthesis & validation
│   │   ├── rollout.py             # Progressive canary rollout (1%->5%->100%) & auto-rollback
│   │   ├── statistics.py          # Deterministic paired bootstrap test
│   │   └── trace.py               # Trace recording & step data structures
│   ├── mcp/
│   │   ├── server.py              # Stdio JSON-RPC 2.0 MCP server (8 tools, 5 resources)
│   │   ├── handlers.py            # MCP tool execution handlers
│   │   └── store.py               # Path-validated atomic control-plane state store
│   ├── agents/
│   │   ├── base.py                # AbstractCodingAgent
│   │   ├── pi_agent.py            # Pi Coding Agent adapter (host & Docker container NDJSON)
│   │   ├── pi_daily.py            # Daily Pi profile snapshot & parity enforcement
│   │   ├── pi_discovery.py        # Host Node/Pi bundle & provider compat discovery
│   │   ├── pi_parser.py           # Incremental Pi NDJSON trace parser
│   │   └── pi_simulator.py        # Offline Pi simulator for unit tests
│   ├── benchmarks/
│   │   ├── base.py                # AbstractBenchmark interface
│   │   ├── native_model_relay.py  # Host-side credential relay for native trials
│   │   ├── pi_daily.py            # Frozen fixture & sandboxed verifier for Daily Pi
│   │   ├── swe_bench.py           # SWE-bench JSON/JSONL dataset, git checkout & predictions.jsonl
│   │   ├── terminal_bench.py      # Terminal-Bench-2.0 light suite (6 seeded tasks)
│   │   ├── terminal_bench2_docker.py # Official Terminal-Bench 2.0 Docker adapter (89 tasks)
│   │   └── terminal_bench41_native.py # Native Linux/Bubblewrap Terminal-Bench 4.1 runner (66 tasks)
│   ├── engine.py                  # End-to-end HarnessEvolutionEngine (multi-round + resume)
│   └── cli.py                     # CLI entrypoint (`benchmark`, `optimize`, `review`, `propose-from-reviews`, `mcp-server`)
├── templates/
│   └── pi_agent_harness/          # Template harness tinh gọn chuẩn cho Pi Coding Agent
└── tests/                         # Unit tests
```

---

## 3. CLI Usage: Tinh chỉnh Pi Agent + `arex-2` bằng `agy` (`gemini-3.8-flash-high`)

### Bước 1: Chạy Baseline với Full User Profile trên 20 task đầu Terminal-Bench 2.0 (20 phút/task)
```bash
python3 -m harness_tune.cli benchmark \
  --manifest templates/pi_user_harness/configs/harness_arex2_user.manifest.json \
  --agent pi \
  --agent-mode real \
  --user-profile \
  --target-model arex-2 \
  --provider local \
  --benchmark terminal_bench_2_full \
  --dataset-path ./datasets/terminal-bench-2 \
  --limit 20 \
  --timeout 1200 \
  --output-dir ./tb2_user_20_baseline
```

### Bước 1b: Chạy baseline Docker trên held-in và held-out (có checkpoint/resume)
```bash
python3 -m harness_tune.cli benchmark \
  --manifest templates/pi_agent_harness/configs/harness_arex2.manifest.json \
  --agent pi \
  --agent-mode real \
  --target-model arex-2 \
  --provider local \
  --benchmark terminal_bench_2_full \
  --dataset-path ./datasets/terminal-bench-2 \
  --timeout 300 \
  --output-dir ./tb2_full_baseline
```

### Bước 2: Tối ưu từ các trace baseline đã lưu (`--baseline-traces`) + Fast Screen
```bash
python3 -m harness_tune.cli optimize \
  --manifest templates/pi_agent_harness/configs/harness_arex2.manifest.json \
  --agent pi \
  --agent-mode real \
  --target-model arex-2 \
  --provider local \
  --orchestrator agy \
  --proposer-model gemini-3.8-flash-high \
  --benchmark terminal_bench_2_full \
  --dataset-path ./datasets/terminal-bench-2 \
  --baseline-traces ./tb2_full_baseline/baseline_traces.json \
  --fast-screen \
  --rounds 1 \
  --max-proposals 2 \
  --timeout 300 \
  --output-dir ./tb2_full_optimized
```

Baseline và checkpoint cũ thiếu định danh đầu vào cần được tạo lại. Nếu đổi model,
manifest, task hoặc cấu hình benchmark, chạy lại baseline trước khi dùng `--baseline-traces`.

Bộ Docker dành khoảng 20% task cho audit trước khi áp dụng `--limit` và `--task-ids`.
Để chạy phần này riêng, thêm `--audit` vào lệnh `benchmark` và dùng output directory riêng.
Kết quả audit được ghi vào `audit_traces.json`. Evaluator quản lý `verification_policy`
và giữ ngưỡng held-out ở `Δp_ho ≥ 0`. Candidate thay đổi cách agent tự kiểm tra qua
các surface như system prompt.

### Chạy nhanh bộ nhẹ (`terminal_bench`, 6 task)
```bash
python3 -m harness_tune.cli optimize \
  --manifest templates/pi_agent_harness/configs/harness_arex2.manifest.json \
  --agent pi \
  --agent-mode real \
  --target-model arex-2 \
  --provider local \
  --orchestrator agy \
  --proposer-model gemini-3.8-flash-high \
  --benchmark terminal_bench \
  --rounds 1 \
  --max-proposals 2 \
  --timeout 180 \
  --output-dir ./optimized_arex2_v2
```

### Đánh giá có review và tổng hợp proposal (`review` / `propose-from-reviews`)
- `benchmark` ghi file hướng dẫn `AGENTS.md` (không ghi đè nếu đã có) vào `--output-dir` và hỗ trợ `--review` để tự động tạo `review.md` chỉ từ kết quả held-in.
- Chạy lại review độc lập trên thư mục kết quả đã lưu:
  ```bash
  python3 -m harness_tune.cli review --output-dir ./tb2_full_baseline
  ```
- Tổng hợp `proposals.json` / `proposals.md` từ các `review.md` và chấm bằng `optimize --proposals`:
  ```bash
  python3 -m harness_tune.cli propose-from-reviews --manifest configs/harness.manifest.json --review ./tb2_full_baseline/review.md --output-dir ./proposals_out
  python3 -m harness_tune.cli optimize --manifest configs/harness.manifest.json --proposals ./proposals_out/proposals.json --output-dir ./scored_out
  ```

### Control Plane MCP Server, Pareto Archive & Canary Rollout
- Khởi chạy MCP Server qua stdio (JSON-RPC 2.0):
  ```bash
  python3 -m harness_tune.cli mcp-server --state-dir ./.harness_mcp_state
  ```
- Hỗ trợ đầy đủ 8 tools (`trace.submit`, `failures.mine`, `candidate.propose`, `candidate.materialize`, `benchmark.run`, `candidate.compare` dùng paired bootstrap, `candidate.promote` hỗ trợ Pareto/canary `1% -> 5% -> 100%` kèm SLO auto-rollback, `candidate.rollback`) và 5 resources (`harness://{id}/{version}`, `trace://{run_id}`, `eval://{experiment_id}`, `failure://{cluster_id}`, `lineage://{harness_id}`).
- `swe_bench` hỗ trợ `--dataset-path` (`.json`/`.jsonl`), `--task-ids`, `--limit`, checkout `base_commit`, xuất `predictions.jsonl` và chạy verifier `test_patch` (cùng 4 task mặc định khi không truyền dataset).

---

## 4. Development & Verification Commands

- **Chạy toàn bộ unit tests**:
  ```bash
  python3 -m unittest discover -s tests -p "*_test.py"
  ```
- **Kiểm tra cú pháp Python**:
  ```bash
  shopt -s globstar && python3 -m py_compile harness_tune/**/*.py tests/*.py
  ```

## Benchmark profile Pi hằng ngày

`benchmark` và `optimize` nhận `--pi-profile daily` với `terminal_bench` và Pi thật.
Chế độ này dùng executable `pi` hiện hành cùng provider, model và thinking level
trong settings Pi. Model phải có endpoint loopback trong `models.json`. Chế độ
này kiểm tra cấu hình gốc trước khi tạo snapshot và dừng nếu gặp tùy chọn
ảnh hưởng hành vi mà snapshot không thể giữ nguyên, ví dụ `shellCommandPrefix`
hoặc custom model headers. Cần `bubblewrap` và bản cài Pi có SDK runtime đi kèm.

Ví dụ manifest tối thiểu trong thư mục harness riêng, với file `append.md` rỗng
đặt cạnh manifest:

```json
{
  "harness_id": "daily-pi",
  "version": "1.0.0",
  "model_profile": {},
  "surfaces": { "system_prompt": "append.md" }
}
```

```bash
python3 -m harness_tune.cli benchmark \
  --pi-profile daily --manifest ./daily-harness/manifest.json \
  --dataset-path ./tasks.json --output-dir ./daily-benchmark

python3 -m harness_tune.cli optimize \
  --pi-profile daily --manifest ./daily-harness/manifest.json \
  --dataset-path ./tasks.json --output-dir ./daily-optimization \
  --baseline-traces ./daily-benchmark/baseline_traces.json \
  --orchestrator heuristic
```

Bỏ `--dataset-path` để dùng sáu task nhẹ có sẵn. Dataset tùy chỉnh dùng
`setup_files` hoặc `workspace_template` để dựng fixture và
`verification_script` để chấm. Mỗi task cần một verifier. Đường dẫn fixture
tương đối tính từ file dataset. Dùng `metadata.split` để chỉ định
`held_in` và `held_out`, hoặc để adapter tự chia đôi danh sách task.
Các lệnh setup và verifier chạy trong Bubblewrap với mạng tách riêng. Pi dùng
mạng của máy để kết nối endpoint model và MCP đã cấu hình, cùng một workspace
mới cho mỗi task và profile chỉ đọc.

Baseline dùng cơ chế dựng prompt, chọn tool và discovery của Pi. Các file
context của task nằm trong fixture. Candidate có thể thêm nội dung vào
`append.md`, sửa `core_tools` hoặc `use_default_tools` trong surface
`tool_policy`, và sửa các bản sao `<skill-name>/SKILL.md` liệt kê trong
surface `skills`. Bản sao skill trong manifest phải khớp nội dung skill
Pi nạp từ profile ban đầu. Pi ghép chỉ dẫn candidate sau addendum hiện có
qua `--append-system-prompt`. Các bản vá và kết quả gate có trong báo cáo
optimization. Candidate chọn tool Pi không cung cấp sẽ bị từ chối riêng,
sau đó optimization tiếp tục với các proposal còn lại. Baseline được chấm lại khi định danh của Pi, profile, MCP,
manifest hoặc fixture thay đổi. Gate yêu cầu kết quả held-out đầy đủ và
`Δp_ho ≥ 0`.

MCP mặc định tắt. Để bật một số tool, truyền `--pi-mcp-config` trỏ tới JSON
riêng của lượt đánh giá:

```json
{
  "servers": {
    "docs": {
      "url": "http://127.0.0.1:9000/mcp",
      "read_only": true,
      "tools": ["search_docs"]
    }
  }
}
```

Dùng endpoint HTTP(S) không yêu cầu credential và đã được cấu hình quyền
chỉ đọc ở phía server. Tool phải quảng bá `readOnlyHint: true`. Pi chỉ
đưa các tool đã chọn vào danh sách tool trực tiếp. `pi_profile_parity.json`
ghi phiên bản, model, thinking level, tool, skill, extension, hash prompt
thực tế và phần khác biệt do MCP đã chọn. Lượt đánh giá dừng trước khi gửi
request tới model nếu đối chiếu profile hoặc kiểm tra MCP thất bại.

### Terminal-Bench 4.1 on Linux

```bash
python3 -m harness_tune.cli benchmark \
  --manifest configs/harness.manifest.json \
  --benchmark terminal_bench_4_1_native \
  --provider local --target-model arex-2 \
  --output-dir ./benchmark_eval_tmp/tb41-native
```

The native runner inventories the 66 tasks from release 4.1.0. Pass a local
checkout or its `tasks/` directory with `--dataset-path`, or let the runner
cache the pinned Git release. Use `--task-ids` with comma-separated IDs or
`--limit` for a smaller run. `--timeout` sets the Pi time budget in seconds.
The default is 1200 seconds (20 minutes) per task.

The runner needs x86_64 Linux, Bubblewrap with working user namespaces,
`mmdebstrap`, `uv`, and a managed Pi installation. It builds a reusable Ubuntu
24.04 root filesystem from OS packages and prepares locked Python dependencies
outside the trial namespaces. Pi supports configured OpenAI-compatible providers
and the built-in Google Gemini, OpenAI, Anthropic, and OpenRouter API keys. For custom
providers, declare image support in the selected model's `input` array when
the model supports it. `HARNESS_NATIVE_MODEL_URL` and `HARNESS_NATIVE_MODEL_KEY`
can supply the endpoint and credential. `HARNESS_NATIVE_MODEL_API` selects
`openai-completions`, `openai-responses`, or `anthropic-messages` for an override. A local
relay holds the credential on the host. Agent and verifier run in separate
namespaces, and the verifier receives the declared artifacts.

`native-report.json` records all selected IDs, per-task outcomes, the pass rate
among graded tasks, and graded coverage out of 66. The report identifies this
configuration as native for comparison with Harbor results. Only graded outcomes
are reused from `native-checkpoints/`. Tasks without a reviewed native recipe
or working runtime are marked blocked with a reason.
