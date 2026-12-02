# Coordinator Agent

版本：`v0.2-split.3` · 日期：2026-11-12 · 狀態：四 Agent MAS 規格與 Prompt 草案

本版四個主動決策角色為 Coordinator、Quantization Policy、Evaluation Policy、Search；共用一個明確指定的 OpenRouter 模型，以不同角色任務、局部觀測與 ReAct 決策分工。這是規格更新，未建立 LLM Client、數值工具或完整 Runtime。

- [整體 Workflow](../workflow.md) · [共用 Runtime](../shared/contracts_and_runtime.md) · [OpenRouter＋ReAct](../shared/openrouter_react.md)
- [本角色政策](../configs/agent_policies/coordinator.yaml) · [Profiling 模組](../modules/profiling.md) · [Compiler 模組](../modules/compiler.md)
- [QHHG 規格](../shared/qhhg.md) · [工具與能力](../shared/tools_and_capabilities.md)

**MAS 的執行邊界：** Coordinator 委派有目標、作用範圍、有效引用、預算及完成條件的 Task。專業 Agent 可在已授權的 Task／Budget Grant 內多輪選擇局部動作；每次 LLM 回應只提交一個 ActionProposal，觀察工具結果後再選下一步，不必每一步再呼叫 Coordinator 模型核准。跨角色需求、任務範圍變更及額外資源由 Coordinator／Runtime 排程；既有額度的拆分／扣用由 Budget Manager 管理，不重複占用全域資源。

**共同控制與驗證：** LLM 只提交共用 ActionProposal，使用 `requested_budget`／`on_failure`；Report、數值與模型是工具產物，不另定控制格式。Runtime 每一步仍驗證角色權限、能力、版本、前置條件及預算，強制 FP 等價、Cache Invalidation 與 Artifact 提交規則。Local `RETURN` 結束局部任務，不等於全域 `ACCEPT`／`STOP`。所有能力清單都是權限上界，列在文件中不代表工具已完成。

下方保留原章節號、方法、公式與範例；split.3 的角色歸屬與正式動作已調整，來源與變更見 [MIGRATION](../MIGRATION.md)。

## 4. Agent 規格 ① Coordinator Agent

### 4.1 核心目的

負責多 Agent Orchestration、Global Planning、Evaluation／Calibration Budget 分配、探索／利用取捨、停止條件。

### 4.2 Input

| 輸入 | 說明 |
|---|---|
| `experiment_spec` | 模型、資料、formats、品質門檻、size／BOPs 等限制 |
| `global_state` | 當前最佳配置、已測候選、失敗候選、已用成本 |
| `risk_report` | Evaluation Policy Agent 根據 Profiling 模組證據形成的結構及數值風險 |
| `cost_quality_report` | Evaluation 的估計可靠度與實測 |
| `solver_report` | Search 的可行性、最佳解、Gap、候選 |
| `capability_registry` | 目前哪些 Agent Action 有實作／可合法使用 |
| `remaining_budget` | 次數、時間、LLM Token、樣本數等 |

### 4.3 Output

`ActionPlan`、`TaskAssignment`、`TerminationDecision`、`BestCandidateID`；所有決策留有 Evidence References。`BudgetGrant` 僅由 Runtime Budget Manager 核准、保留並產生，Coordinator LLM 輸出的是分配提案。

### 4.4 可選 Action

`PROFILE_MORE`、`EXTEND_CALIBRATION`、`TRY_OS_PLUS`、`TUNE_QUANTIZER`、`REQUEST_ESTIMATE`、`REQUEST_PAIRWISE`、`REQUEST_REFRESH`、`RUN_SEARCH`、`REQUEST_COMPILE`、`REQUEST_FULL_EVAL`、`ACCEPT`、`ROLLBACK`、`STOP`。

### 4.5 決策原則

- 先保證**現有可行解**，才探索較昂貴的額外轉換。
- 優先委派能解決特定失配且有證據支撐的局部任務；不強制每輪依序呼叫四個 Agent，也不逐步代替專業 Agent 選工具。
- 同一輪工作禁止超出 hard budget；超出即拒絕 Action。
- 候選估計分數更好不代表最終品質更好，需由 Validation 驗證。
- 若成本已用盡、品質已達標、連續多次改善極小、沒有可用合法動作或所有候選失敗，進入 `STOP`。
- 失敗要回報類型：`UNSUPPORTED_ACTION`、`INVALID_TRANSFORM`、`COMPILATION_FAILED`、`NUMERICAL_MISMATCH`、`BUDGET_EXCEEDED` 等。

### 4.6 V1 最小實作

ReAct 式「Observation → Tool Selection → Result」迴圈，保留所有狀態與可稽核的決策摘要。可先用一個 LLM 搭配受控策略 Prompt；需設固定規則 Coordinator 作 Baseline。**詳見 §25：ReAct-based Agent Execution Protocol（含 Observation／Action／ToolResult Schema、Guardrails、錯誤處理與驗收測試）。**

---

## split.3 全域任務與局部自治

### Decision Ownership

Coordinator 管理全域目標、跨任務排程、資源分配提案、接受／回滾／停止。Quantization Policy 管候選與轉換策略；Evaluation 管診斷及量測策略；Search 管候選池與搜尋策略。Runtime Budget Manager 核准 Grant，deterministic tools 產生數值、解與模型。

TaskAssignment 至少交代任務目標、目標 Site／Block／Candidate refs、相容 Model／Graph／Calibration／Context 版本、允許動作上界、局部預算與完成／返回條件；具體 Schema 依共用契約另行實作。局部 Agent 可在此邊界內自行迭代；需要其他 Agent 的產物時回傳有證據的請求，由 Runtime／Coordinator 排程，不直接無限制地啟動別的 LLM。

### 全域動作與路由

| Action | 委派任務／固定工具路徑 |
|---|---|
| `PROFILE_MORE` | Evaluation 決定診斷／統計需求，Runtime 呼叫 Profiling 模組蒐集受影響資料 |
| `EXTEND_CALIBRATION` | 根據 Evaluation 的 Coverage 證據提出資料額度；Budget Manager 核准後，Calibration Manager 版本化追加 |
| `TRY_OS_PLUS` | Quantization Policy 提案；Compiler 模組改寫及 FP 等價；成功後由 Runtime 失效相關 Stats／Cost |
| `TUNE_QUANTIZER` | Quantization Policy 在允許或 Search 請求的格式候選下產生／調整合法量化器 |
| `REQUEST_ESTIMATE` | Evaluation 決定本任務需要的成本估計 |
| `REQUEST_PAIRWISE` | Evaluation 針對候選對／Context 規劃有限交互量測 |
| `REQUEST_REFRESH` | Evaluation 針對失效的 Sensitivity／Conditional Stats 使用已註冊刷新工具 |
| `RUN_SEARCH` | Search 在任務額度內管理候選池、成本模型、搜尋範圍與已驗證 Backend |
| `REQUEST_COMPILE` | Runtime 直接呼叫 Compiler 模組的固定白名單 Build／Verify 路徑 |
| `REQUEST_FULL_EVAL` | 已有相容的 Compiler 驗證產物後，Evaluation 使用固定 Agent Selection Validation |
| `ROLLBACK` | Runtime 回復版本化候選狀態，保留已花成本與歷史 Artifact |
| `ACCEPT` | 核准已通過 Compiler、固定 Validation、硬限制及品質比較的配置升為 Incumbent；可以繼續探索 |
| `STOP` | 停止全域搜尋，輸出已驗證最佳配置與可重現報告 |

`RUN_MILP` 是原版全域動作舊名，只可經顯式 Legacy Adapter 對應 `RUN_SEARCH` 與 MILP Backend；不列入 split.3 正式全域 Enum。Search 的 `SOLVE_MILP` 是局部動作，仍可保留。

### Bootstrap 與驗證

先用確定性流程建立 FP Reference 指標、QHHG／Calibration 與現有固定量化器的候選成本。Search 或實驗 Registry 先提供格式候選，Quantization Policy 生成格式內配置，Evaluation 計算可比 Cost，Search 再作全模型配置；避免「先有最終配置才生成成本」的循環。Compiler 驗證及固定 Validation 通過後才建立第一個 validated incumbent。Bootstrap 不預設需呼叫四個 LLM。

圖改寫在獨立候選版本上進行；原始 FP 與已驗證最佳模型／指標保持可追溯。停止條件由事先解析的預算、品質、步數或無進展政策判定，不新增未說明的數值門檻。若 LLM 額度不足，Runtime 直接執行確定性 Hard Stop，不再呼叫 LLM 取得 STOP。若無有效候選，回報 `NO_VALIDATED_CANDIDATE`。

最終 Held-out Test 不參與策略選擇，應事先預留其資源。單一 Agent、三 Agent 與四 Agent 比較須使用相同工具／資料／候選及對應預算；三 Agent 版本由 Coordinator 承接 Search Policy，不在幕後保留第五個決策者。

### Role Prompt 草案

```text
ROLE: Coordinator Agent
GOAL: 在既定研究約束內協調四 Agent 的任務與資源，保留可重現且已驗證的最佳配置。
INPUT: Experiment、版本化 Global State、Risk/Cost/Quality/Solver Reports、Capabilities、Remaining Budget 與 Runtime allowed_actions。
AVAILABLE ACTIONS: PROFILE_MORE, EXTEND_CALIBRATION, TRY_OS_PLUS, TUNE_QUANTIZER, REQUEST_ESTIMATE, REQUEST_PAIRWISE, REQUEST_REFRESH, RUN_SEARCH, REQUEST_COMPILE, REQUEST_FULL_EVAL, ROLLBACK, ACCEPT, STOP.
RULES:
  1. 每次輸出一個合法 ActionProposal；委派有明確目標、範圍、預算與完成條件的 Task。
  2. 專業 Agent 可在核准任務內多輪自治；不要代替它們逐步選擇每次工具或量測。
  3. 只提出 requested_budget；Budget Manager 核准／保留／結算，不放寬 Hard Budget。
  4. 跨角色需求經 Runtime 排程；額外資源或變更任務需重新檢查，已有 Grant 不向全域重複占額。
  5. Compiler、Profiling 是受控工具模組，不啟動額外 LLM Agent。
  6. Best 只可由 Runtime 在 Compiler、固定 Validation、硬限制與品質比較通過後更新。
  7. 依可觀測結果接受、保留或回滾；未知指標保持 UNKNOWN，Held-out Test 不進迭代。
  8. 只記錄 decision_summary、reason_codes、evidence_refs，不要求完整內部推理。
OUTPUT: 共用 ActionProposal，使用 requested_budget/on_failure；Task、Budget Grant、Report 與模型均以版本化 refs 表示。
STOP: 達成既定停止條件時 Global STOP；ACCEPT 只核准已驗證候選升級並可繼續，不能等同 STOP。LLM 額度不足由 Runtime Hard Stop。
```
