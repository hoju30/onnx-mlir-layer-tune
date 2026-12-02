# 實作路線、待決事項與驗收

[文件索引](README.md) · [整體 Workflow](workflow.md)

版本：`v0.2-split.3` · 日期：2026-11-12。沿用 §14、§16、§17、§19、§20、§26 的章號，更新四 Agent、程式模組與多輪局部自治；版本來源見 [MIGRATION](MIGRATION.md)。

本文件集中維護 Reference State Machine、建議程式目錄、里程碑、待決實作細節、Definition of Done 與 Acceptance Gates。

§16 描述未來程式庫的四 Agent／兩模組結構；本資料夾仍是規格包，沒有可執行 Runtime。§14／§25 程式片段均為 Reference Pseudocode，實作時以 [正式契約](shared/contracts_and_runtime.md) 的欄位、Grant 及路由為準。

需要開 Issue 時，先對照 §26.2 M0–M8；研究方法與成效則以 [實驗與消融](research_plan.md) 驗證。

第一階段四角色共用 OpenRouter 模型，ReAct 同時用於全域委派及專業角色的局部多輪決策；設定見 [共用 Backend 範例](configs/llm_backend.example.yaml)，API／重試規則見 [整合規格](shared/openrouter_react.md)。首階段只需一種已驗證搜尋 Backend，其他方法可 unavailable；下方檢查、Mock 與 API Smoke 均為未來驗收，本次沒有執行真實 API。

---

## 14. Coordinator 的狀態機與 Reference Pseudocode

### 14.1 狀態

`INIT → PROFILED → BASELINE_ESTIMATED → SEARCHED → VALIDATED → (REFINE | STOP)`

補充可恢復狀態：`WAITING_FOR_TOOL`、`TOOL_FAILED`、`BUDGET_EXHAUSTED`、`INFEASIBLE`、`ROLLBACK`。

### 14.2 Pseudocode

```python
# Reference design only; adapters, schemas and persistence need implementation.
state = load_or_create_versioned_state(experiment_spec)
state = ensure_deterministic_baseline(state)  # Profiling + BC/SQNR + MILP + QDQ + validation
policies = load_policies(["coordinator", "quantization_policy", "evaluation", "search"])

while not runtime.hard_stop(state):
    # Keep a ready specialist task active for several local actions until
    # RETURN/suspension; Coordinator runs for new delegation or escalation.
    task = scheduler.next_ready_task_or_coordinator(state)
    if task is None:
        state = runtime.finish_or_record_unresolved_tasks(state)
        break
    obs = runtime.build_task_observation(state, task)
    allowed = runtime.compute_allowed_actions(obs, capability_registry)
    if not allowed or not budget_manager.can_reserve_llm_request(task):
        state = runtime.finish_task_without_llm(state, task)
        continue

    # Shared helper reserves LLM resources before every call, allocates from
    # any existing task grant, and counts one global/local proposal attempt.
    # All attempts share max_agent_steps; rejected proposals do not refund steps.
    proposal = backend.propose_with_budget_accounting(task.role, obs, allowed)
    checked = runtime.preflight_and_reserve_once(proposal, state, task, allowed)
    if not checked.ok:
        state = runtime.record_rejection(state, proposal, checked.error)
        continue

    if checked.route_kind == "control_transition":
        state = runtime.commit_checked_return_or_global_transition(state, task, proposal)
        # Local RETURN completes its task. Global ACCEPT promotes only a verified
        # candidate and continues the run; only STOP or a hard limit ends the run.
    elif checked.route_kind == "agent_task_request":
        state = scheduler.commit_authorized_request_or_escalation(state, task, checked)
        # Split covered resources from parent grant; never reserve them globally
        # again. Suspend waiting tasks instead of spending LLM calls polling.
    else:
        state = runtime.execute_commit_and_settle_once(state, task, proposal, checked)
        # Actual usage is charged once, including failure/retry. Parent-grant
        # closure releases only confirmed unused reservation, not a second charge.

emit_final_report_with_authorized_heldout_test(state.validated_incumbent)
```

**測試原則：** Evaluation Policy 未量測新候選，不能把較佳估計稱為「已改善 PPL」。專業角色可多輪自治，但每步受 Runtime／Grant 驗證；只有 Coordinator 的合法全域接受，才能將通過 Compiler 及完整 Validation 的候選升為 Incumbent。局部 RETURN 在額度用盡時仍可回報，不要求新的工具 Grant。

**共用計數與帳務：** `max_agent_steps`（範例值 40）是整個 Run 全部角色的提案嘗試總上限，包含 Global／Local 與被拒絕的提案；局部迴圈不能另外各得 40 步。所有 LLM 呼叫由 §25.9 的 `propose_with_budget_accounting` 先保留資源，不能保留時由 Runtime 結束／暫停，不再詢問 LLM。父 Grant 已保留的資源只做內部分配，實際成本依 Ledger 結算一次；未知 API 用量保留待對帳，不填零或先釋放其費用保留額度。

---

## 16. 建議的實作目錄結構

```text
agentic_mpq/
├── configs/
│   ├── experiment.yaml
│   ├── capability_registry.yaml
│   ├── llm_backend.yaml
│   ├── agent_policies/           # coordinator / quantization_policy / evaluation / search
│   └── modules/                  # profiling / compiler
├── agents/
│   ├── coordinator.py
│   ├── quantization_policy.py
│   ├── evaluation.py
│   └── search.py
├── modules/
│   ├── profiling.py
│   └── compiler.py
├── contracts/
│   ├── action_schemas.py
│   ├── artifact_schemas.py
│   └── enums.py
├── graph/
│   ├── onnx_graph_builder.py
│   ├── pattern_matcher.py
│   ├── qhhg_schema.py
│   └── interaction_graph.py
├── calibration/
│   ├── sampler.py
│   └── coverage.py
├── tools/
│   ├── profiling_tools.py
│   ├── osplus.py
│   ├── quantizer_tools.py
│   ├── cost_estimators.py
│   ├── interaction_estimators.py
│   ├── search_backends/          # MILP + HiGHS first; capability-gated extensions
│   ├── compiler_adapter.py
│   └── evaluator.py
├── storage/
│   ├── database.py
│   ├── artifacts.py
│   └── cache.py
├── runners/
│   ├── baseline.py
│   └── agentic.py
├── runtime/
│   ├── dispatcher.py
│   ├── budget_manager.py
│   ├── observation_builder.py
│   └── local_agent_runner.py
├── tests/
│   ├── test_graph_patterns.py
│   ├── test_transform_equivalence.py
│   ├── test_quantizer_legality.py
│   ├── test_cache_invalidation.py
│   ├── test_milp_constraints.py
│   └── test_reproducibility.py
└── results/
```

**注意：** 不需要移動或改寫既有 BC／SQNR／MILP／ONNX-MLIR 原始實作。第一步先寫 `tools/` Adapter，讓 Agent 以統一契約呼叫既有可重現流程。

---

## 17. 分階段實作（Roadmap）

| Phase | 目標 | 必須完成的 Deliverables | 驗收條件 |
|---|---|---|---|
| **P0：Baseline 封裝** | 穩定既有管線 | BC／SQNR、MILP、QDQ、Eval、Run Manifest | 固定 Seed 能重現既有結果；保留 Logs |
| **P1：Graph＋Profiling** | 產生結構化模型風險 | QHHG、SwiGLU／Residual Pattern、Stats、Calibration Manifest | Pattern 辨識正確、節點映射可靠、Coverage 可追蹤 |
| **P2：Evaluation Policy** | 使 Estimator 可選 | BC／SQNR Selection、Selective Pairwise、Conditional／Progressive Refresh | 同 Budget 下能與固定策略比較 |
| **P3：四 Agent 分層閉環** | 全域委派與局部多輪自治 | 四角色 Typed Actions、Local Runner、一種可用搜尋 Backend、DB／Cache | Coordinator 不微管每步；Grant／協作請求可追蹤、可回滾 |
| **P4：Quantization Policy 方法整合** | 擴充聯合轉換／量化候選 | OS+ 等價性、Tensor／Channel、Range、Rounding Tools | 候選合法、依賴與失效正確，改善及成本可歸因 |
| **P5：結構與方法擴充** | 逐項加入已驗證策略 | Rotation／Optimized Rounding／MoE；可選 LP_RELAXATION_REPAIR／PARETO_BEAM | 每個方法有 Adapter、可行性／失敗檢查與消融，不必同時完成全部 |
| **P6：Hardware-aware（未來）** | 真實低位元執行 | Kernel、Lowering、Latency Benchmarks | 真實 Kernel 與端到端 Latency 均能量測 |

**建議 MVP**：P0–P3 以 Coordinator＋Quantization Policy＋Evaluation Policy＋Search 為正式四角色介面，工具只開放已驗證能力；Profiling／Compiler 為程式模組。Quantization Policy 先用現有合法方法，P4 再增加 OS+ 等能力；角色可因無合法候選而返回，不得用空殼角色的存在宣稱 MAS 已有效。

---

## 19. 驗收清單（Definition of Done）

### 19.1 系統一致性

- [ ] Agent 輸入／輸出都有 Schema 驗證，不能傳未知 Action。
- [ ] 每個 Action 可追溯到 Evidence、Tool、版本、資料與成本。
- [ ] 有固定規則 Baseline 可重現。
- [ ] Coordinator 提出全域資源配置，Budget Manager 保留／結算；三個專業角色多輪消耗同時受局部 Grant 與全域時間／Forward／Backward／Full Eval／LLM Token 上限限制。
- [ ] Runtime 每步驗證局部動作；跨角色請求不自增額度，Local RETURN 不變成 Global STOP／ACCEPT。
- [ ] 最終 Incumbent 必須通過 Compiler 和 Validation，不能只靠 Cost Proxy。
- [ ] 工具失敗可回滾，不覆蓋已知最佳合法配置。
- [ ] OpenRouter 設定缺漏、回應無效與失敗路徑有 Mock 驗證；無效提案不得執行工具，失敗與 Retry 成本須可追蹤（split.2 增補）。

### 19.2 Profiling／Calibration

- [ ] ONNX Graph 的 Op–Tensor 關係與 Node ID 可驗證。
- [ ] Residual、SwiGLU、Attention、MoE Pattern 有對應單元測試。
- [ ] Calibration Manifest 保存 Seed、Sample IDs、Token Coverage。
- [ ] `CANDIDATE_INTERACTION` 與 `MEASURED_INTERACTION` 明確區分。

### 19.3 Quantization／Transformation

- [ ] Quantization Policy 只產生 Backend／Tool 合法的聯合轉換與格式內參數候選。
- [ ] 整數路徑第一版固定 Symmetric、Signed、Static，不含 Per-group。
- [ ] 可選 Granularity、MinMax／Percentile／MSE／KL、Nearest／Stochastic／Optimized；未實作的 Rounding 標記 unavailable。
- [ ] OS+ 有 FP 等價性、Shape／Op 支援與補償路徑測試。
- [ ] Rotation 未啟用前不可被 Coordinator 調用。
- [ ] Transformation 後能正確刷新受影響的 Quantization Cost。

### 19.4 Evaluation／Search

- [ ] BC／SQNR 與 ΔNLL 依量綱分開保存。
- [ ] Pairwise／Conditional Cost 保存 Context 和候選設定。
- [ ] Estimator 的排序準確性有定量測試，不憑 LLM 主觀評價。
- [ ] Search 的候選池／補測／局部或全域重搜有證據；實際配置由工具計算，LLM 不宣稱未證明的最優。
- [ ] 已啟用 Backend 的可行性、Objective、Status、Timeout 可追蹤；MILP 額外保存 Solution Gap。LP 修補或 Beam 擴充不得跳過硬限制驗證。
- [ ] Estimated Size／BOPs 不被誤稱為測得的硬體 Latency／Energy。

---

## 20. 待確認議題（Open Decisions / Implementation Questions）

下列**不應阻擋 MVP**，但實作到相關階段時需要明確版本化：

1. **粒度與 Axis**：不同 Conv／MatMul 的 Weight／Activation Per-channel Axis 定義；Backend 是否允許 Activation Per-channel。
2. **Quantizer Optimized Rounding**：AdaRound-like Tool 的精確演算法、Training-free/PTQ 定義、適用 Weight 範圍、輸出和執行成本。
3. **Stochastic Rounding**：是模擬時每次使用隨機 rounding，還是一次性確定 Weight；要固定 Seed 和重複驗證策略。
4. **KL Calibration**：Histogram Bin／Quantization Bin／Threshold Search 的實作細節與可用 Tensor Types。
5. **OS+ Legal Sites**：在目前 ONNX／MLIR Pattern 中哪個位置存在合法補償途徑；對 SwiGLU 的不同 Projection 不可套用同一個 rewrite 假設。
6. **Cost Unit Calibration**：BC、SQNR、KL 等 proxy 如何供同一 MILP 使用；先做單 estimator 搜尋或學習校正映射。
7. **Interaction Selection Policy**：採固定結構規則、排序不確定度、Expected Value of Information 或 Agent Policy；需有比較基準。
8. **Candidate Factorization**：Search 格式與 Quantizer 設定、OS+ 是否聯合展開；第一版候選量可用 Top-k／Budget 限制。
9. **MoE Eval Protocol**：Fix-route／Dynamic-route 各自作何用途；兩種情境的統計不可混合。
10. **LLM 實作細節**：Provider 入口已定為 **OpenRouter**，控制策略已定為 **ReAct**，四角色共用模型 `claude-sonnet-5-5`；仍待指定 Prompt 版本、SDK／Adapter、Timeout／Retry、Token／API Cost 上限。GEPA／MASPO 留作後續離線 Prompt Improvement，不是目標模型 Fine-tuning；細節見 [整合規格](shared/openrouter_react.md)。
11. **Hardware Phase**：只有自有 Kernel／Lowering 及端到端 Benchmark 可信後，才加入 Latency 目標。
12. **Search 擴充**：先凍結一種可重現 Backend；LP_RELAXATION_REPAIR 需定義鬆弛、離散修補及無可行解處理，PARETO_BEAM 需定義展開、裁剪及約束檢查，驗證前不得啟用。

---

## 26. 與既有規格的整合、遷移與新增驗收（新增）

### 26.1 文件與程式對應

| 章節位置 | 本版維護內容 | 建議模組 |
|---|---|---|
| §2／§5 Graph Builder + Profiling | §24.1–24.10 的型別、抽取、Pattern、風險、版本與測試 | `graph/onnx_graph_builder.py`, `graph/pattern_matcher.py`, `graph/qhhg_schema.py` |
| §3 I/O Contract | §24.3 JSON Graph Artifact、§25.3/25.4 Observation／Action | `contracts/graph_schema.py`, `contracts/action_schemas.py` |
| §4／§14 Coordinator | 全域委派、局部多輪 Runner、Runtime Guard、State／ToolResult | `runners/agentic.py`, `agents/coordinator.py`, `runtime/local_agent_runner.py` |
| §8 Evaluation | 診斷／追加資料需求、自適應測量、Interaction Candidates 與 Tool Result | `agents/evaluation.py`, `modules/profiling.py`, `tools/interaction_estimators.py` |
| §6／§7 Quantization Policy | 聯合轉換／量化候選與 Compiler Module 邊界 | `agents/quantization_policy.py`, `modules/compiler.py` |
| §9 Search | 候選池、缺成本協作、有限已測交互成本、全域／局部重搜 | `agents/search.py`, `tools/search_backends/` |
| §12 Cache | §24.8 Invalidation、§25.5 Atomic Commit | `storage/cache.py`, `runtime/budget_manager.py` |
| §18 Ablation | §25.10 Agentic vs Rule-based Comparison | `runners/baseline.py`, `tests/test_agent_policy.py` |

### 26.2 實作優先順序（可直接轉成 Issue／Milestone）

| 順序 | Issue / Deliverable | 完成定義 |
|---|---|---|
| `M0` | Frozen Existing Baseline | 原 BC/SQNR＋MILP＋QDQ＋Quality Evaluation 能以 Manifest 重現 |
| `M1` | QHHG Basic Graph | `build_qhhg`、Producer/Consumer/Initializer/Shape、source mapping，`G01,G07,G09,G11` 通過 |
| `M2` | Architecture Pattern Matcher | Residual／SwiGLU 可辨識，`G02,G03,G04` 通過；MoE/Attention 如未支持明確標註 |
| `M3` | Calibration Annotation + Risk Report | 統計可掛至 Tensor／Site，按版本失效，Interaction 只標 Candidate |
| `M4` | 分層 Typed Action Runtime | 四角色路由、Observation/Action/Result Schema、Grant／Local Runner、跨角色請求、Trace／Rollback；Mock 驗證多輪消耗／RETURN／超額／失敗及原 `R03–R10`，檢查 OpenRouter 設定與重試成本，不需真實 API |
| `M5` | 四 Agent ReAct MVP | 四角色在有限子任務內多輪自治，接上 Profiling／Compiler 與一種已驗證 Search Backend，只有全域接受可升 Incumbent；共用 model_id 已指定 `claude-sonnet-5-5`，填妥憑證／限制並解析最終模型 ID 後做最小 API Smoke，記錄用量與失敗，不視為成效證據 |
| `M6` | 四 vs 三 Agent 主消融 | 三 Agent 將 Search 策略併 Coordinator；保留 Quantization／Evaluation Policy、同資訊／模型／工具／候選全集／資料／總預算，完整計通訊與重試；再比較規則／單 Agent／固定 Evaluation Policy |
| `M7` | Quantization Policy 方法集 | 完成 OS+ Rewrite 等價性、聯合候選、合法量化搜尋及失效處理，加入端到端局部迴圈 |
| `M8` | 可選方法／Backend 擴充 | Rotation／Optimized Rounding／MoE、LP_RELAXATION_REPAIR／PARETO_BEAM 逐項實作驗證，僅 Registry 確認能力後啟用 |

### 26.3 新增的正式產物

```text
artifacts/<run_id>/
  source_model.onnx              # FP source model (or immutable content-addressed ref)
  graph.json                     # qhhg/0.2
  source_mapping.json            # Op/Tensor ↔ source ONNX/MLIR
  pattern_report.json            # verified / partial / unsupported patterns
  graph_validation.json          # topology, referential integrity, shape warnings
  calibration_manifest.json      # sample/token IDs, seed, split, preprocessing version
  profile_stats_index.json       # stat refs, version and axis metadata
  interaction_candidates.json    # UNMEASURED structure-risk edges
  cost_table.json                # measured/estimated scores, units, contexts
  best_config.json               # best VALIDATED configuration
  agent_trace.jsonl              # ReAct observations/actions/tool outcomes
  capability_registry.json       # actual runtime support, not assumed
  evaluation_report.json         # validation metrics + final held-out test
  run_manifest.json              # tool/model/dataset/code version & budgets
```

### 26.4 正式驗收 Gate

**Gate A（QHHG 可用）**：QHHG 可以穩定重建資料流、定位 Gate／Up／Down、記錄 calibration annotations，並和 ONNX 節點反向對應；只看到 Pattern 不會產生假 ΔNLL。

**Gate B（分層 ReAct 可用）**：Coordinator 委派有界子任務，專業角色各自多輪 `Observation → Action → ToolResult`；每步 Runtime 檢查且可恢復，Local RETURN 不越權接受／停止，工具失敗、通訊與成本可追蹤。

**Gate C（分工價值可驗證）**：以四 Agent vs Search 策略併 Coordinator 的三 Agent 為主比較，固定模型、資訊可及性、資料、候選全集、工具及總預算；報告 Accuracy/PPL、達標成本、LLM 通訊／重試、合法動作及改善歸因。輔以規則／單 Agent／固定 Evaluation Policy，沒有增益也如實呈現。

### 26.5 標準與研究來源（供實作參考）

- ONNX IR Specification: <https://onnx.ai/onnx/repo-docs/IR.html>
- ONNX Shape Inference: <https://onnx.ai/onnx/repo-docs/ShapeInference.html>
- ProGraML, *A Graph-based Program Representation for Data Flow Analysis and Compiler Optimizations* (ICML 2021): <https://proceedings.mlr.press/v139/cummins21a.html>
- ReAct, *Synergizing Reasoning and Acting in Language Models*: <https://arxiv.org/abs/2210.03629>
- 本文件上方的 BC／SQNR、QDQ、MILP、OS+ 等 Tool 內容為本研究的**既有基礎／計畫**；實際可用程度以執行中的 Capability Registry 與對應版本的程式碼測試為準。

**版本定位**：本包保留 QHHG、Pattern、數值 Annotation、Interaction、Typed Tool、State／Cache 及可重現性驗收，現行控制層更新為四角色分層 MAS。舊角色及逐工具控制的歷史內容見 MIGRATION／封存；本文件 Pseudocode 仍需工程實作。
