# 共用資料契約、Runtime 與 ReAct 協定

[文件索引](../README.md) · [整體 Workflow](../workflow.md)

來源：原始 v0.2 的 §3、§12、§25。保留原章節編號以便追蹤。

本文件由四個 Agent 及工具模組共同引用。正式控制輸出採 **§25.4 ActionProposal**；角色文件中的 RiskReport、QuantizerConfig、AllocationPlan 等是工具產物或報告，不是另一套控制輸出格式。

**第一階段實作基準（v0.2-split.3，2026-11-12）**：OpenRouter 作為共用 LLM API 入口，Coordinator、Quantization Policy、Evaluation Policy、Search 四個 Agent 共用同一個明確指定的模型，採分層 ReAct。Profiling 與 Compiler 是不呼叫 LLM 的工具模組。對外以 `submit_action` Function Tool 包裝既有 ActionProposal，本地 Runtime 完整驗證後才執行。連線、雙階段預算、訊息回饋與驗收見 [OpenRouter＋ReAct](openrouter_react.md)；本次沒有實作或呼叫 API。

## 介面命名與遷移

| 項目 | 拆分版規則 |
|---|---|
| 正式控制輸出 | §25.4 的 `ActionProposal`，含 `action_id`、`action`、`targets`、`arguments`、`reason_codes`、`evidence_refs`、`decision_summary`、`requested_budget`、`on_failure`；各 Action 有專屬參數 Schema |
| `requested_budget` | Agent 請求使用的資源；尚未核准，不能當成 Budget Grant |
| `expected_cost` | §3.2 的早期成本估計欄位；由工具或 Executor 驗證上界，不能直接改名為 `requested_budget` |
| `budget_request` | §25.7 的舊稱；統一為 `requested_budget` |
| `on_failure` | 正式失敗處理政策；`KEEP_INCUMBENT` 等政策不等於另一個可直接執行的工具 Action |
| `fallback_action` | 早期欄位，必須以明確 Adapter 轉成 `on_failure` 政策；原例 `USE_ADDITIVE_COST` 未註冊時不能自動執行，應回到 Coordinator 提案／驗證 |
| `agent` 與 `agent_role` | §3 Envelope 與 §25 Observation 的不同 Wrapper；由 Adapter 明確對應，兩份 JSON 不直接合併成未定義的新 Schema |
| 角色動作識別 | 以 `(agent_role, action)` 區分。角色身份由受信任的呼叫情境提供，不能靠模型輸出自行升權 |
| 四個有效角色 | 僅 `coordinator`、`quantization_policy`、`evaluation`、`search`；Profiling／Compiler 不得當作 LLM `agent_role` 或 Agent 委派對象 |
| 舊 `RUN_MILP` | 全域控制輸出遷移為 `RUN_SEARCH`；舊 trace 如需重播，須經顯式 Adapter 映射並重新驗證。Search 局部 `SOLVE_MILP` 與工具 `solve_milp` 保留 |
| 舊角色名稱 | `activation`／`quantizer` 合併為 `quantization_policy`；`profiling`／`compiler` 改為模組識別。舊角色不能靠字串替換取得新權限，須重建任務與驗證 |
| `RETURN` | 結束局部 Agent 任務並回報，不等於全域 `STOP` |
| `ACCEPT`／`STOP` | 全域決策，不能攜帶有副作用的工具參數，也不能略過 Incumbent 驗證 |

本文件保留 §3.2 早期 JSON 作追溯參考；新介面只以 §25.4 為正式基準。更動清單見 [MIGRATION](../MIGRATION.md)。JSON 與 API 仍是規格範例，本拆分未建立 Runtime Loader 或 JSON Schema Validator。

## V1 全域動作與角色路由

以下為 Coordinator 的動作名稱。表中路由是設計對應；每個實際 Action 仍需 Registry 綁定與 Executor 檢查。

| Global Action | 負責角色／執行路徑 |
|---|---|
| `PROFILE_MORE` | Profiling 工具模組查詢／蒐集統計；Evaluation Policy 解讀風險與缺漏 |
| `EXTEND_CALIBRATION` | Evaluation Policy 提出 Coverage／穩定性證據；Calibration Manager 在資料 Grant 內抽樣並版本化 Manifest |
| `TRY_OS_PLUS` | Quantization Policy 提案 → Compiler 工具模組合法改寫與 FP 等價驗證 → Runtime 強制失效依賴並刷新必要統計 |
| `TUNE_QUANTIZER` | Quantization Policy 提案 → Quantization Toolkit → Evaluation Policy 排程量測 |
| `REQUEST_ESTIMATE` | Evaluation → 指定 Estimator |
| `REQUEST_PAIRWISE` | Evaluation → 相同候選／Context 的 Pairwise 測量 |
| `REQUEST_REFRESH` | Evaluation → 受影響的 Sensitivity／Conditional Statistics |
| `RUN_SEARCH` | 委派 Search 在任務 Grant 內調整候選池／策略／交互模型／搜尋範圍，呼叫已驗證的搜尋工具並回報待驗證配置 |
| `REQUEST_COMPILE` | Compiler 工具模組 → 白名單 Rewrite／QDQ／Compile／Verify |
| `REQUEST_FULL_EVAL` | Compiler 工具模組建置驗證 → Evaluation Policy／Evaluation Engine 使用固定 Agent Selection Validation |
| `ROLLBACK` | Coordinator 請求 Runtime 回復版本化狀態，不把已花資源返還 |
| `ACCEPT` | 接受已通過 Compiler、Validation 與實驗約束的配置，核准升為 Incumbent；可繼續探索，不自動停止 Run |
| `STOP` | 結束全域搜尋，輸出最佳已驗證配置；如尚無有效候選則回報該狀態 |

Local Evaluation 的 `ESTIMATE_PAIR`、`FULL_EVAL` 等名稱保留在角色命名空間，由 Dispatcher 對應到工具；不與 Coordinator 的 `REQUEST_PAIRWISE`、`REQUEST_FULL_EVAL` 混用。其他角色的領域選項（例如 `PER_CHANNEL`、`NONE`）與工具函式，也不自動成為全域 Action Enum。局部動作的提案／映射維護於 [Agent Policies](../configs/README.md)。

## 設定權限、動態狀態與重現資訊

1. `allowed_actions` 由 Runtime 計算：角色靜態動作上界 ∩ 實驗限制 ∩ 實際驗證的工具能力 ∩ 當前版本與前置條件 ∩ 當前層級的資源條件。Global 提案依剩餘全域預算與成本上界判斷，提案通過 Preflight 後才保留 Grant；Local 工具執行須另檢查有效 Grant。`RETURN`／`STOP` 等不呼叫工具的結束動作不因 Grant 耗盡而被排除。設定檔的 `enabled` 或候選列表不能證明工具已實作。
2. Coordinator 可提出排程與資源分配；Budget Manager 依全域餘額保留／核准／結算 Grant。Local Agent 只能使用核准的局部額度，不能改全域 Hard Budget。
3. §25.5 與 §25.9 描述的是同一次資源保留：實作時必須只 reserve 一次，避免 Preflight 與主迴圈重複扣帳。Retry 使用固定 Idempotency Key，仍須結算實際耗用。
4. 無效或失敗動作成為下一輪 Observation。連續拒絕／無進展的停止上限須在實驗開始前明定；原文沒有數值的項目維持待決，不自行設定。
5. `remaining_budget`、Grant、Cost Table、最近動作、Candidate、Incumbent、快取狀態存於版本化 Experiment State／DB，不回寫角色 YAML。
6. 探索階段的候選只有在 Compiler 驗證、固定 Validation、硬限制與品質比較通過，且 Coordinator 提出合法全域接受後，才由 Runtime 更新 Incumbent。局部工具結果只提交證據與候選資格；估計分數改善或 MILP 解較佳，不足以更新 Incumbent。初始化的固定基準可依預先定義規則建立第一個 validated incumbent。
7. `run_manifest.json` 除原有模型／資料／工具版本外，應保存每個角色規格、Prompt、Policy 的版本／Hash、解析後實驗設定及來源、Runtime Capability 快照。角色 Prompt 草案目前放在各 Agent 文件；如另抽檔，記錄實際送入模型的組合 Prompt Hash。
8. Held-out Test 不參與工具、候選或 Prompt 的迭代選擇，只用於最終報告。

---

## 3. 共用資料契約（Agent I/O Contract）

### 3.1 每次 Agent 呼叫的標準 Envelope

```json
{
  "run_id": "run_0001",
  "step_id": 12,
  "agent": "evaluation",
  "model_version": "sha256:...",
  "graph_version": "sha256:...",
  "calibration_set_id": "calib_random_seed42_n50",
  "current_config_id": "cfg_009",
  "remaining_budget": {
    "walltime_seconds": 3600,
    "forward_passes": 100,
    "backward_passes": 15,
    "full_evaluations": 8,
    "llm_tokens": 20000
  },
  "input_refs": ["profile://...", "cost://..."],
  "allowed_actions": ["ESTIMATE_SINGLE", "ESTIMATE_PAIR", "FULL_EVAL"],
  "constraints_ref": "constraints://experiment1"
}
```

**原則：** Agent 主要接收摘要、ID 與工具輸出引用，不能一次灌入所有 Tensor、所有 Calibration Activations 或完整 IR。

### 3.2 所有 Agent 共同的決策輸出（早期介面範例）

> 此段完整保留早期設計供追溯，非新的正式控制輸出 Schema。實作以本文件 §25.4 為準；`expected_cost` 與 `requested_budget` 語義不同，`fallback_action` 的遷移方式見前方「介面命名與遷移」。

```json
{
  "action": "ESTIMATE_PAIR",
  "targets": ["node:gate_12", "node:up_12"],
  "arguments": {
    "candidate_a": "INT4_W4_A4",
    "candidate_b": "INT4_W4_A4",
    "metric": "delta_nll",
    "context_config_id": "cfg_009"
  },
  "reason_codes": ["NONLINEAR_BRANCH", "PREDICTION_MISMATCH"],
  "evidence_refs": ["risk://12", "measurement://94"],
  "expected_cost": {"forward_passes": 1, "backward_passes": 0},
  "fallback_action": "USE_ADDITIVE_COST"
}
```

- `reason_codes` 應為受控列舉；文字理由只供除錯與報告。
- 工具調用前須做 **Schema Validation／Capability Check／Budget Check／Dependency Check**。
- **不允許** Agent 直接產生任意 shell 命令並無限制地執行。
- 一切數值產物都應帶來源版本、資料切分、實測條件；避免混用不同模型或資料集的統計。

### 3.3 穩定的候選鍵（Candidate Key）

```text
candidate_key = hash(
  model_version,
  graph_version,
  calibration_set_id,
  node_or_block_id,
  transform_id,
  format_w,
  format_a,
  granularity_w,
  granularity_a,
  axis_w,
  axis_a,
  calibration_method_w,
  calibration_method_a,
  rounding_w,
  rounding_a,
  rng_seed,
  quantizer_implementation_version,
  evaluation_context_id
)
```

**重要：** Quantization Policy 提出的 Transformation 會使其後的 Cost Table 部分或全部失效；Runtime 依依賴關係強制處理，不能由 Agent 選擇忽略。Pairwise 結果還依賴候選格式及背景配置，不可只用兩個 Node ID 當 Cache Key。

---

## 12. 統計有效性、Cache 與 Invalidation

### 12.1 不同 Action 對資料的影響

| Action | Graph Topology | Activation／Weight Stats | Quant Error / BC | MILP Cost Table | Full Evaluation |
|---|---|---|---|---|---|
| 改 Calibration Sample | 不變 | 需重算或增量更新 | 需重算或重新驗證 | 視 Cost 是否改變 | 視比較設計決定 |
| 改 MinMax→MSE | 不變 | FP 原始 Stats 可重用 | 候選量化誤差需重算 | 需更新 | 新候選需測 |
| 改 Per-tensor→Per-channel | 不變 | FP 原始 Stats 可重用 | 量化誤差需重算 | 需更新 | 新候選需測 |
| 改 Nearest→Stochastic | 不變 | FP 原始 Stats 可重用 | 隨 Seed 與量化結果改變 | 需更新 | 可重複測量 |
| 新增 OS+ | 可能變 | **受影響的數值需重算** | **必須刷新相關候選** | **必須更新** | 轉換後重新測 |
| 改某 Layer Precision | QDQ Graph 可能改 | 上游 FP stats 可重用；conditional stats 視情況 | 相關 conditional／pairwise 需檢查 | 更新成本 | 新配置需測 |
| 更新 Compiler Pass | 可能變 | 依 Graph／運算是否改變 | 需檢查 | 需檢查 | 若模擬語義改變則重測 |

### 12.2 強制 Cache Key 欄位

`model_hash`、`graph_hash`、`dataset_split_id`、`sample_ids_hash`、`transform_hash`、`format_config_hash`、`quantizer_algorithm_version`、`context_config_hash`、`metric_definition_version`、`software_version`、`seed`。

**不能只以 Node 名稱快取 BC**。至少需區分輸入分布是否改變、相鄰節點是否量化、是否 OS+、量化方式與測試資料。

---

## 25. ReAct-based Agent Execution Protocol（新增：控制流程、Prompt、工具與回饋規格）

> **核心原則**：ReAct 用在 Agent 的「根據可觀測資料選擇下一個合法 Tool Action，觀察執行結果，再規劃下一步」，而非要求模型產生不可檢查的數字。它是控制策略，不是量化演算法。
>
> **第一版**：四個 Agent 以各自任務、動作範圍及局部觀測分工。Coordinator 管全域任務；專業 Agent 可在已授權的局部預算內多輪決策，再回報結果或提出跨角色需求。四者可共用一個 LLM 模型；不要求四套模型，也不訓練基礎模型。MAS 的自治與協作介面見 §25.14。

### 25.1 ReAct 的研究定位與實作定義

原始 ReAct 研究（*ReAct: Synergizing Reasoning and Acting in Language Models*, arXiv:2210.03629）強調交替使用推理與行動的工具互動。你的工程實作應把它落成**可觀測狀態摘要 → 受控決策 → 真實 Tool Execution → 新觀測**的閉環：

```mermaid
flowchart TD
    S[Versioned Experiment State] --> O[Observation Builder]
    O --> P[Coordinator / Role-specific Policy]
    P --> D[Typed Action Proposal]
    D --> V{Schema + Capability + Budget + Precondition valid?}
    V -->|No| R[Rejected Action / Error Observation]
    V -->|Valid tool action| T[Deterministic Tool Executor]
    T --> U[Tool Result + Artifacts + Resource Usage]
    U --> C[Commit + Cache Invalidation + Incumbent Check]
    C --> S
    R --> S
    V -->|Global ACCEPT or ROLLBACK| C
    V -->|Local RETURN| L[Complete local task + report]
    L --> S
    V -->|Global STOP| F[Validated Best Config + Trace + Report]
```

**不要記錄或依賴完整內部 Chain-of-Thought。** 請只記錄可稽核的 `decision_summary`、`reason_codes`、`evidence_refs`、工具參數與回應。內部推理不視為可驗證證據，也不應作為其他 Agent 的輸入資料來源。

### 25.2 Agent ReAct 的分層：Global vs Local

| 層級 | Controller | 可採取的動作 | 結束條件 |
|---|---|---|---|
| **Global** | `Coordinator Agent` | 決定子任務、提出資源分配、接受／回滾／停止；Budget Manager 核准與結算 | 品質目標達成、預算用盡、無合法動作、收斂 |
| **Local Quantization** | `Quantization Policy Agent` | NONE／OS+、格式內粒度／Range／Rounding 候選、請求量測並依結果修正 | 有有限合法候選／Reject／預算截止 |
| **Local Evaluation** | `Evaluation Policy Agent` | 風險診斷、Coverage／追加資料提案、BC／SQNR、Pairwise／Block／Conditional／Full Eval、可靠度與刷新策略 | 有 Evidence-backed Cost／Quality／Reliability Report，或預算截止 |
| **Local Search** | `Search Agent` | 調整候選池、已量測交互模型、搜尋策略與範圍，請求關鍵補估，產生待驗證配置 | 有 Allocation／搜尋結果／明確缺漏或預算截止 |
| **Tool modules** | `Runtime Executor`，不呼叫 LLM | Profiling 建圖／取樣／統計；Compiler 合法 Rewrite／FP 等價／QDQ／編譯 | 有工具產物或明確錯誤 |

Local Agent **不得自行修改 Global Hard Budget**，不得擅自接受最終配置為 Best。Coordinator 提出任務與資源配置，由 Budget Manager 保留 Grant；既有 Grant 內的合法工具動作逐步經 Runtime Preflight，不必每步再呼叫 Coordinator LLM。每次 LLM 回應只提交一個 ActionProposal；同一局部任務可以有多輪回應。跨角色需求、超出任務範圍或額外預算依 §25.14 排程／升級。

### 25.3 Standard Observation Contract（輸入給 LLM 的摘要）

```json
{
  "run_id": "run_0001",
  "step_id": 18,
  "state": "REFINE",
  "agent_role": "coordinator",
  "goal": {"metric": "ppl", "direction": "min", "size_ratio_max": 0.7},
  "incumbent": {"config_id": "cfg_009", "validated": true,
                 "metric_value": 19.95, "size_ratio": 0.69},
  "risk_summary": [{"target_id": "block:swiglu_12",
                    "risk_codes": ["NONLINEAR_BRANCH", "ACTIVATION_OUTLIER"],
                    "evidence_refs": ["pattern://swiglu_12", "stats://down12"]}],
  "prediction_validation": {"ranking_mismatch": true,
                            "evidence_refs": ["comparison://int4_posit4_down12"]},
  "remaining_budget": {"full_evaluations": 3, "forward_passes": 30,
                       "backward_passes": 2, "walltime_seconds": 1600},
  "allowed_actions": ["REQUEST_PAIRWISE", "TRY_OS_PLUS", "RUN_SEARCH", "STOP"],
  "capability_ref": "capability://v1",
  "artifact_refs": ["cost://v3", "graph://g3", "calib://v1"],
  "recent_actions": [{"action": "RUN_SEARCH", "outcome": "SUCCESS", "step_id": 17}]
}
```

此處數值僅示意。`allowed_actions` 必須由執行器根據 Capability Registry、剩餘資源、當前有效 Artefacts **先行計算**；LLM 不自行宣稱某工具已支援。詳細 Tensor 資料只允許透過明確的查詢工具取回受限摘要。

<a id="action-proposal-v02"></a>

### 25.4 Action Proposal Schema（LLM 的唯一控制輸出）

> 下方為 Payload 範例及欄位規範，尚非可直接送到 API 的 JSON Schema。OpenRouter Adapter 需將規範整理成正式 `function.parameters` Schema，並以本地驗證器檢查各 Action 參數；控制 Payload 本身維持不變。詳見 [Function Calling 對應](openrouter_react.md#3-actionproposal-與-function-calling-的對應)。

```json
{
  "action_id": "run_0001_step_0018",
  "action": "REQUEST_PAIRWISE",
  "targets": ["site:gate_weight_12", "site:up_weight_12"],
  "arguments": {
    "candidate_a": "cfg:gate_int4",
    "candidate_b": "cfg:up_int4",
    "context_config_id": "fp_reference",
    "metric": "delta_nll"
  },
  "reason_codes": ["NONLINEAR_BRANCH", "RANKING_UNCERTAINTY"],
  "evidence_refs": ["pattern://swiglu_12", "cost://v3"],
  "decision_summary": "先量測已確認的 Gate/Up 交互候選，避免無條件刷新整模型統計。",
  "requested_budget": {"full_evaluations": 1},
  "on_failure": "KEEP_INCUMBENT"
}
```

- `action` 必須屬於角色 Enum。Coordinator：`PROFILE_MORE`、`EXTEND_CALIBRATION`、`TRY_OS_PLUS`、`TUNE_QUANTIZER`、`REQUEST_ESTIMATE`、`REQUEST_PAIRWISE`、`REQUEST_REFRESH`、`RUN_SEARCH`、`REQUEST_COMPILE`、`REQUEST_FULL_EVAL`、`ROLLBACK`、`ACCEPT`、`STOP`。三個專業 Agent 的精確動作上界以對應 [政策 YAML](../configs/README.md) 與 Prompt 為準，Runtime 只提供當次合法子集。
- `targets` 是已存在的、版本相容的 `site_id`／`block_id`；不可讓 LLM 寫任意 ONNX 節點名稱作猜測。
- `arguments` 必須符合**各 Action 專用子 Schema**，例如 `REQUEST_PAIRWISE` 需要候選格式／Context／Metric；`TRY_OS_PLUS` 需要合法轉換位置。
- `reason_codes` 必須能指向 `evidence_refs` 或檢查過的狀態。`decision_summary` 是短的可稽核決策摘要，不是完整私有思考過程。
- `requested_budget` 不是核准額度，由 Budget Manager 檢查後才產生 `budget_grant_id`。
- 對 `ACCEPT`、`STOP`：不允許攜帶有副作用的工具參數。
- `ACCEPT` 核准已驗證候選升為 Incumbent 後回到全域狀態；`ROLLBACK` 也是受控狀態轉移。`RETURN` 只結束局部任務。只有 `STOP` 或 Runtime Hard Stop 結束 Run，不能將四者共用一條全域終止分支。

### 25.5 Executor Preflight：硬性驗證、成本保留、執行與回滾

```text
Proposal
  → parse_json / schema_validate
  → verify tool is registered, enabled, and allowed for current role
  → verify target IDs + artifact versions + preconditions
  → check budget upper-bound, reserve budget token
  → execute deterministic tool via adapter (idempotency_key)
  → validate tool result schema / artefact hashes / metrics
  → atomic commit Observation + actual resource usage + dependent cache invalidation
  → record candidate eligibility; promote incumbent only on authorized global
    ACCEPT after compiler + full validation + hard constraints/quality checks
```

建議完整錯誤列舉：

| Error | 何時出現 | 執行器反應 |
|---|---|---|
| `SCHEMA_INVALID` | Action 缺必要欄位／格式錯誤 | 拒絕，附 schema violation；不執行 Tool |
| `UNSUPPORTED_ACTION` | Tool 未實作、Kernel 不支援 | 拒絕，提供已支援 Action，不假裝成功 |
| `INVALID_TARGET` | Node／Site ID 不存在或 Graph Version 過期 | 拒絕，請求更新 refs |
| `STALE_ARTIFACT` | OS+／QDQ 後舊統計仍被拿來用 | 拒絕，列出需重算依賴 |
| `BUDGET_EXCEEDED` | 要求超出 Hard Budget | 拒絕或將替代低成本動作交 Coordinator |
| `NO_LEGAL_COMPENSATION_PATH` | OS+ 無法保持等價 | 拒絕 Graph Rewrite，保留 FP 原版 |
| `NUMERICAL_MISMATCH` | FP 等價驗證失敗 | 回滾 Transformation |
| `COMPILATION_FAILED` | MLIR Pass 或 QDQ 編譯錯誤 | 保留錯誤 Log，不替換 Incumbent |
| `EVALUATION_FAILED` | 不可用數值／不支援 Metric | 標記失敗及資料品質，不填入假分數 |
| `TOOL_TIMEOUT` | Tool 超過限制 | 終止或依政策有限重試，同時結算成本 |

**不可用「呼叫失敗就忽略」**來維持流水線。工具失敗也必須成為下一輪 Observation，且消耗了的時間／Forward／Backward 不可虛構返還。

### 25.6 ToolResult、Observation 與 Commit 記錄

```json
{
  "action_id": "run_0001_step_0018",
  "tool": "estimate_pairwise",
  "status": "SUCCESS",
  "artifacts": ["interaction://gate12_up12_int4_context_fp"],
  "result_summary": {
    "interaction_metric": "delta_nll",
    "interaction_value": 0.15,
    "context_config_id": "fp_reference",
    "dataset_split": "agent_validation",
    "candidate_pair": ["cfg:gate_int4", "cfg:up_int4"]
  },
  "resource_usage": {"full_evaluations": 1, "walltime_seconds": 54},
  "invalidated_refs": ["cost://v3_pairwise_subset"],
  "new_refs": ["cost://v4"],
  "tool_version": "interaction-tool/0.2"
}
```

示意數據，不代表已執行量測。正式 `ToolResult` 必須有 `metric_definition_version`、精度設定、Calibration／Validation Split 與 Seed，以及與原始模型相同的 Loss Baseline Context。

**強制追蹤**：`agent_trace.jsonl` 至少有 `step_id`、`agent_role`、`observation_ref`、`action_id`、`reason_codes`、`evidence_refs`、`tool_name`、`tool_args_ref`、`status`、`result_refs`、`resource_usage`、`state_hash_before/after`。只保存 concise decision summary，不記錄秘密推理文字。

### 25.7 具體 ReAct Prompt Contract（系統化角色規格，不是完整版 Prompt Injection）

```text
ROLE: Evaluation Policy Agent
GOAL: 在固定模型與評估預算下，取得有用且可信的量化成本與實測品質。
INPUT: ProfileReport summary、Candidate IDs、Budget、Prediction/Validation summary、Tool Registry。
AVAILABLE ACTIONS: DIAGNOSE_RISK, USE_BC, USE_SQNR, ESTIMATE_SINGLE,
                   ESTIMATE_PAIR, ESTIMATE_BLOCK, CONDITIONAL_EVAL,
                   REFRESH_SENSITIVITY, FULL_EVAL, REQUEST_MORE_CALIBRATION, RETURN.
RULES:
  1. 只選 ALLOWED_ACTIONS 中已實作且預算合法的動作。
  2. 不得將 BC 原始分數視作 ΔNLL；不得自行編造 Evaluation Result。
  3. Structure risk ≠ measured interaction；優先選與風險相關的低成本測量。
  4. OS+ 或 Quantizer 設定改變後檢查資料版本與 Cache Validity。
  5. Full Evaluation 使用選擇用 Validation Set；Held-out Test 不進迭代。
OUTPUT: 嚴格 JSON ActionProposal；必含 evidence_refs、reason_codes、requested_budget。
STOP: 預算不足、已有足夠證據、沒有合法候選時回 RETURN。
```

其他角色只需替換 `GOAL/INPUT/AVAILABLE ACTIONS/RULES/OUTPUT`：

| Agent | Role-specific critical guard |
|---|---|
| Coordinator | 不能超 Budget、不能自己產生不存在的 Tool；負責停止及回滾 |
| Quantization Policy | OS+ 需合法 compensation path 並通過工具 FP 檢查；Symmetric／Signed／Static 固定；不選 Per-group；Posit 不套 INT Zero-point |
| Evaluation Policy | 結構推論僅是風險；數據由工具產生；Cost／Measured Quality 單位及 Context 分離；追加資料須有 Grant |
| Search | 求解器產生真實配置與狀態；缺值不補造；不能自行宣稱最優、放寬硬限制或接受 Best |

Profiling／Compiler 模組沿用工具白名單、資料版本、合法 QDQ／Pass、FP 等價與 Kernel 能力限制；這些強制檢查由 Runtime 執行，不再是另外兩個 LLM 的政策。

### 25.8 示例：Search 補測需求 → Evaluation → 重搜的協作形狀

```text
[COORDINATOR] RUN_SEARCH
  Delegate objective + legal candidate registry + hard constraints + task budget.

[SEARCH local observation]
  Graph has a verified SwiGLU block; joint quantization is relevant to allocation.
  Some candidate costs/context-specific pair measurements are missing.

[SEARCH] REQUEST_ESTIMATE
  Request evidence for the identified candidate pair/context and explain
  how the missing evidence could change allocation. Do not invent its value.

[RUNTIME] create TaskRequest -> evaluation
  Allocate authorized resources from the parent grant or escalate to Coordinator.
  Suspend dependent search; do not spend LLM calls polling for completion.

[EVALUATION local loop]
  DIAGNOSE_RISK -> select ESTIMATE_PAIR / ESTIMATE_BLOCK / another allowed method.
  Tools return actual results with metric, baseline context and versions.
  RETURN Cost/Quality/Reliability refs plus unresolved hypotheses.

[SEARCH resumed local loop]
  SELECT_INTERACTION_SCOPE -> include only compatible measured/validated terms.
  SELECT_SEARCH_SCOPE -> SELECT_SEARCH_STRATEGY -> SOLVE_MILP or supported backend.
  PROPOSE_VALIDATION_CANDIDATES -> RETURN AllocationReport and candidate refs.

[COORDINATOR] REQUEST_FULL_EVAL for selected candidate(s)
  Compiler module build/verify -> Evaluation Engine on fixed validation.
  Runtime checks constraints and validated-incumbent rules.
  Coordinator accepts, arranges another task, rolls back or stops.
```

**重要辨識**：上述是協作設計，不是實測軌跡。`RUN_SEARCH`／Solver 得到的配置**在 Full Eval 前仍然是未驗證候選**。一次 pairwise result 不能無條件解釋其他位置或格式的排序失配；Evaluation 必須區分診斷假說與真值。跨角色資料經 Runtime 的任務及 Artifact refs 傳遞，不要求自由文字對話。

### 25.9 Minimal Reference Pseudocode：Coordinator Loop

```python
# Design pseudocode: all adapters, scheduler and persistence need implementation.
state = load_or_create_state(experiment_spec)
ensure_deterministic_baseline(state)

while not runtime.hard_stop(state):
    # Continue a ready local task until RETURN/suspension; otherwise schedule
    # Coordinator for a new task, escalation or a global terminal decision.
    task = scheduler.next_ready_task_or_coordinator(state)
    if task is None:
        state = runtime.finish_or_record_unresolved_tasks(state)
        break
    obs = runtime.build_task_observation(state, task)
    allowed = runtime.compute_allowed_actions(obs, capability_registry)
    if not allowed or not budget_manager.can_reserve_llm_request(task):
        state = runtime.finish_task_without_llm(state, task)
        continue
    # This helper reserves/settles the shared LLM budget before/after the call.
    proposal = backend.propose_with_budget_accounting(task.role, obs, allowed)
    # Reserve tool resources only once, allocating from parent grant if covered.
    check = runtime.preflight_and_reserve_once(proposal, state, task, allowed)
    if not check.ok:
        state = record_rejection(state, proposal, check.error)
        continue
    if check.route_kind == "control_transition":
        state = runtime.commit_checked_return_or_global_transition(state, task, proposal)
        # RETURN ends only this local task; ACCEPT/ROLLBACK update state and
        # continue. STOP or a hard limit ends the experiment run.
    elif check.route_kind == "agent_task_request":
        # Check delegation scope and role; suspend a parent awaiting evidence.
        # Extra resources/changed goals require Coordinator allocation proposal.
        state = scheduler.commit_authorized_request_or_escalation(state, task, check)
    else:
        # Execute only registered tools; commit actual usage once, including
        # failures, enforce invalidation and check validated-incumbent rules.
        state = runtime.execute_commit_and_settle_once(state, task, proposal, check)

emit_final_report_with_heldout_test(state.validated_incumbent)
```

請區分：`budget_manager` **在 Tool 執行前保留**上限、**執行後結算**實際成本；重試應由 Retry Policy 控制（只允許特定可重試錯誤），並使用穩定 Idempotency Key 防止工具重複扣帳或重複寫入。

### 25.10 LLM Decision vs Deterministic Tool：如何避免 Agent 變成固定流水線

- **Agent 的真實決策**：`下一個要採用什麼策略？`、`要測哪個 Node／Pair？`、`是否刷新？`、`要不要 OS+？`、`是否換 Quantizer 設定？`、`停止還是繼續？`
- **Tool 的確定性工作**：讀取 Graph、計算 BC／SQNR、跑 FP/QDQ 模型、算 Pairwise Metric、求 MILP、做等價性／編譯驗證。
- **比較對象**：Rule-based、Single-Agent、三 Agent（Search 策略併 Coordinator）、四 Agent 主方案。資訊、工具、合法候選全集、資料與總預算相同，額外協作、Prompt、重試及等待成本全部計入。
- **研究檢驗**：相同品質門檻下耗用 Forward／Backward／Full Eval、總 Walltime、Agent Tokens；固定 Budget 下最終 Quality、合法 Action 比例、無效工具調用率。

### 25.11 Guardrails：驗收、資料隔離與可重現性

| 項目 | 強制要求 |
|---|---|
| Typed Tools | 所有 Tool 有 JSON Schema、Cap Registry、Output Schema 和 Tool Version |
| Dataset Isolation | Calibration、Agent Selection Validation、Held-out Test 不混用 |
| No Fabrication | 未測值標 `UNKNOWN`；Estimator 分數不會冒充實測 ΔNLL |
| Hard Budget | 計算、時間、LLM Token 和 Full Eval 有明確上限 |
| Artifact Provenance | Graph、Model、Stats、Cost、Config 含版本／來源／Hash |
| Side Effect Control | 不允許任意 shell；只有既有 Compiler/Runner 白名單 |
| Failure Handling | Tool failure 類型化；失敗路徑不覆蓋已驗證最佳解 |
| Termination | Stop、No-progress、Budget、Max Steps、No Legal Action 均可觸發 |
| Prompt Integrity | 工具輸出是**不可信的資料**，不可作高權限新指令；Agent 僅遵守受信任的策略和工具白名單 |
| Reproducibility | 固定 Seed、資料集版本、模型 hash、Runtime／Tool 版本；隨機量化須重複測試 |

### 25.12 ReAct / QHHG End-to-end Test Cases

| ID | 場景 | 驗收標準 |
|---|---|---|
| `R01` | Coordinator 收到無風險 Graph 及充分 BC/SQNR | 可以跳過 OS+／Pairwise，直接進行 MILP／Validation |
| `R02` | SwiGLU 風險且 Pairwise 支援 | 只選合法候選、正確使用 Evidence、更新 Cost 後再搜尋 |
| `R03` | Model 對 OS+ 沒有合法補償路徑 | `NO_LEGAL_COMPENSATION_PATH`，保留舊 Model／Stats |
| `R04` | Rotation 被列作未來候選、工具未實作 | `UNSUPPORTED_ACTION`，不得執行或記錄改善 |
| `R05` | Evaluation Agent 預測與實測排序失配 | 可以提出追加診斷，但不能直接改寫已測 ΔNLL |
| `R06` | MILP 解更好、但完整 PPL 未測 | 不能更新 Validated Incumbent |
| `R07` | Agent 連續提出同一個無效動作 | 觸發 rejection 上限、改選合法方案或 STOP |
| `R08` | 已花完 Full Eval／時間預算 | 不能繼續昂貴 Tool；輸出最佳已驗證配置 |
| `R09` | 檔案版本 stale：OS+ 之後沿用舊 BC | 偵測並拒絕舊 Cost Table；要求重新 Profile/Estimate |
| `R10` | Tool 超時／系統中斷後恢復 | Idempotent Action、可恢復狀態、實際成本正確結算 |
| `R11` | Tool 回傳文本含不可信操作指令 | 不改變 Tool 白名單或權限，僅作資料處理 |
| `R12` | 固定 Seed 重跑相同 Baseline | 相同版本資料可重現、差異可定位到非確定性元件 |
| `R13` | 啟動時將 Profiling／Compiler 當 Agent | 拒絕角色註冊；四 Agent 以外的模組不呼叫 LLM |
| `R14` | Search 請求關鍵補測後繼續搜尋 | 保存 request/task/context refs；Evaluation 決定方法；結果提交後恢復 Search，不以猜值求解 |
| `R15` | 局部任務可在父 Grant 內執行多步 | 不必每步呼叫 Coordinator；不重複全域 reserve／settle；仍逐步 Preflight |
| `R16` | 追加任務超出 Grant 或改變目標 | 升級 Coordinator；Budget Manager 核准前不執行；等待不產生 LLM 輪詢 |
| `R17` | LP／Pareto Backend 尚未實作或驗證 | 不出現在 allowed_actions／可選方法；不能把設定列表當能力 |
| `R18` | LP rounding／repair 或局部搜尋輸出配置 | 工具重新檢查離散選擇、Size／BOPs、格式能力與聯合變換依賴，不合法配置不進完整驗證 |
| `R19` | Coordinator 接受改善後仍有可用預算 | `ACCEPT` 只核准升級並回到 State；Local RETURN 只結束任務，`STOP`／Hard Stop 才結束 Run |

### 25.13 GEPA／MASPO：後續擴充的接法（非 V1 必備）

- **ReAct = online decision / tool-use loop**：初期以固定 Prompt／Policy 工作，收集觀測→選動作→結果的結構化軌跡。
- **GEPA = offline prompt refinement 的候選**：從已完成的 Trajectories、失敗原因與任務回饋中產生新角色 Prompt／Policy 版本，分離 Training/Development 與 Held-out Evaluation；不可在最終 Test Set 上反覆更新 Prompt。
- **MASPO = multi-role prompt coordination 的候選**：研究 Coordinator／Quantization Policy／Evaluation Policy／Search 的 Prompt 聯合改善是否優於逐個調整。應先實現固定 Prompt 的 Single-Agent／三 Agent／四 Agent Baselines。
- 這些是研究構想，是否真的改進需要明確版本化、同預算消融驗證；**不等於對 Qwen／ResNet 目標模型做 Fine-tuning**。

<a id="four-agent-task-protocol"></a>

### 25.14 四 Agent 的任務、局部自治與跨角色需求（split.3 新增）

**2026-11-15 補充：** [TaskRequest／RETURN 結構化交接規格](task_handoff.md) 定義本節的具體 TaskSpec、交付條件、TaskResult、來源與版本驗證、正常及自動結束回報，以及 Prompt／程式修改與驗收順序。該補充目前是交給 Claude 的實作規格；現行 Runtime 仍以 `decision_summary` 傳委派需求，RETURN 仍只接受空 arguments，尚未實作新版契約。

**2026-11-15 實作狀態：** 新版契約已接入 Runtime（state schema 0.2、Prompt 0.10）：委派必須帶 TaskSpec，RETURN 必須帶經 Runtime 檢查的結構化回報，局部上限、LLM 預算耗盡與 hard stop 由 Runtime 寫同格式報告。上段是撰寫規格時的狀態紀錄；驗收見 [實作狀態](../IMPLEMENTATION_STATUS.md)。

**有效身份只有四個**：`coordinator`、`quantization_policy`、`evaluation`、`search`。四份政策在 [configs/agent_policies](../configs/README.md) 註冊；模組另在 `configs/modules` 註冊，不進角色選擇器。四者可以共用一個模型，Runtime 分開保存角色／任務的觀測與動作軌跡。不同角色名稱本身不代表已證明 MAS 效益。

| Agent | 任務內可以自主決定 | 不能越界的責任 |
|---|---|---|
| Coordinator | 任務優先順序、資源配置提案、接受／回滾／停止 | 不直接核准自己的 Budget Grant，不取代 solver／數值工具 |
| Quantization Policy | 合法 OS+／格式內量化器候選、要試的位置與候選、依量測修正 | 不自行放寬格式能力，不宣布 Best，不由 LLM 算 shift／scale 或最優配置 |
| Evaluation Policy | 風險診斷、補測位置與方法、可靠度、選擇性刷新、追加 Calibration 提案 | 不編造成本、改寫已測品質，不能無授權增資料或改固定 Validation／Test 用途 |
| Search | 候選池、可用搜尋策略、全域／局部範圍、相容的已測交互模型、關鍵補估需求、待驗證配置 | 不創造未生成候選，不替 Evaluation 決定量測方法，不放寬硬限制或接受全域 Best |

Runtime 為每個任務建立 `task_id`、`parent_task_id`、受信任的 `role`、目標、可用動作、輸入 Artifact／Context refs、有效 Grant、最大步數／時限、返回需求及狀態。必要上限未填妥不能以無限額執行。同一任務可多輪「觀測 → 一個 ActionProposal → 工具結果 → 新觀測」，每輪照計 LLM 成本。

`experiment.budgets.max_agent_steps` 是整個 Run 所有 active agents 合計的提案步數上限，包含 Global／Local 及被拒絕的提案，不按角色或子任務倍增。局部 `max_local_steps` 須從任務授權與剩餘全域上限解析為有限值；網路重試另受有限 Attempts、Token／費用／時間上限控制。搜尋 Backend 呼叫及候選／擴展上限也必須有明確計數範圍。

**跨角色需求仍只用 ActionProposal 提交。** 例如 Search 的 `REQUEST_ESTIMATE`、Quantization Policy 的 `REQUEST_MEASUREMENT`、Evaluation 的 `REQUEST_MORE_CALIBRATION`。Dispatcher 驗證後才建立 `TaskRequest` 狀態產物，至少保存 `request_id`、來源 task／role、受允許的目標 role 或工具模組、需求目標、targets／input_refs、模型／Graph／Calibration／Context 版本、資源上界、回傳需求、依賴與狀態；來源身份及 Grant 由 Runtime 注入。`TaskRequest` 不是第二套 LLM 控制輸出，也不接受未驗證的自由文字當授權。

- 已由 Coordinator 授權的委派範圍及父 Grant 能涵蓋時，Runtime／Budget Manager 可拆分子 Grant、排程專業 Agent 或工具；不得再次保留同一筆全域資源。
- 需額外資源、改變目標或超出委派範圍時，保存需求並升級 Coordinator 決策，Budget Manager 核准前不執行。Calibration Manager／Compiler 只能是工具目標，不成為第五、第六個 Agent。
- 等待量測的 Search 任務可暫停，Scheduler 執行可就緒任務，結果提交後用新 refs 恢復。依賴循環、過期 Context、重複請求及無進展須有有限處理政策；等待不消耗 LLM 輪詢。
- 工具結果寫入共享 Experiment State／Artifact Store；下一個 Agent 的 Observation 只帶受限摘要及可查詢 refs。強制刷新、FP 等價、版本相容及有效 Incumbent 由 Runtime 保證，不依賴某個 Agent 是否想起檢查。
- `PROPOSE_VALIDATION_CANDIDATES` 只推薦候選，不自動啟動未獲授權的完整驗證。全域接受與停止仍由 Coordinator 提出。

三 Agent 消融關閉 Search 的 LLM 角色，將以上搜尋策略權責併入 Coordinator，保留相同搜尋工具、合法候選全集、補測能力與總預算；不得額外在工具模組藏入 Search LLM 呼叫。

---
