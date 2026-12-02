# 四 Agent 設定導覽

版本：**v0.2-split.3**；日期：**2026-11-12**。本目錄是規格與設定範例，尚無 Loader、Agent Runtime 或新增數值工具，未呼叫 API；所有工具能力仍需啟動探測。

- [整體 Workflow](../workflow.md)
- [共用契約與 Runtime](../shared/contracts_and_runtime.md)
- [工具與能力](../shared/tools_and_capabilities.md)
- [實驗設定](experiment.example.yaml)：保留原研究模型、資料、候選與預算數值；新增四 Agent 主方案、三 Agent 消融及有限搜尋設定。
- [能力登錄](capability_registry.example.yaml)：`reported` 不代表 `verified`；Policy 或實驗候選不能把未實作工具變成可用。
- [共用 OpenRouter 後端](llm_backend.example.yaml)：有效 Agent 共用同一個已解析 Model；[傳輸與 ReAct 方案](../shared/openrouter_react.md)。
- [歷史來源雜湊與遷移資訊](../source_manifest.json)：來源文件即使不在工作區，仍可依歷史 SHA256 追蹤；Active 設定不引用缺失的來源檔。

## 權威索引與角色

`experiment.example.yaml` 的 `spec_metadata.active_roles`、`role_policy_refs`、`tool_module_refs` 是主方案的權威索引。Active Agent 只有四個：

| Active Agent | 規格與 Prompt | 政策 |
|---|---|---|
| Coordinator | [規格](../agents/coordinator.md) | [YAML](agent_policies/coordinator.yaml) |
| Quantization Policy | [規格](../agents/quantization_policy.md) | [YAML](agent_policies/quantization_policy.yaml) |
| Evaluation | [規格](../agents/evaluation.md) | [YAML](agent_policies/evaluation.yaml) |
| Search | [規格](../agents/search.md) | [YAML](agent_policies/search.yaml) |

| Deterministic Tool Module | 規格 | 設定 |
|---|---|---|
| Profiling | [規格](../modules/profiling.md) | [YAML](modules/profiling.yaml) |
| Compiler | [規格](../modules/compiler.md) | [YAML](modules/compiler.yaml) |

Profiling / Compiler 的 `execution_kind` 為 `deterministic_tool_module`、`llm_enabled: false`，不能作 `target_role`，沒有角色 Prompt、LLM turn 或自主 Agent loop。Runtime 依 Task / Policy / Grant 呼叫模組工具。Quantization Policy 整合合法表示轉換與格式內量化器政策；Evaluation 負責風險診斷、量測策略及抽樣追加提案；實際抽樣仍由 Profiling Module 執行。

## 四 Agent 主方案與三 Agent 消融

`role_resolution.selected_variant` 預設 `FOUR_AGENT`，有效角色使用四 Agent 權威索引，Search 在任務與 Grant 內自主選擇搜尋策略。

`THREE_AGENT` 的有效角色只有 `coordinator`、`quantization_policy`、`evaluation`。Search Policy 轉交既有 Coordinator Prompt，Coordinator 以相同規則產生 `RUN_SEARCH` 參數並由 Runtime 執行工具；不建立 Search LLM Agent、不額外增加隱藏 LLM turn。Search YAML 在此方案只是政策資料引用，不是啟用角色。兩方案須使用相同 Model、工具、候選、資料切分、全域預算與 Seed，並記錄實際角色解析與政策綁定。

## Search 第一階段設定

Global 動作使用 `RUN_SEARCH`，預設 Backend 為 `MILP_HIGHS`；Search 局部 `SOLVE_MILP` 保留為明確工具動作。舊 `RUN_MILP` 僅能經顯式 Legacy Adapter 遷移為 `RUN_SEARCH` 並指定 `MILP_HIGHS`；舊 Backend ID `HIGHS_MILP` 遷移為 `MILP_HIGHS`，均不混入 Active 動作列舉。

Search 的自主決策包含候選池、已驗證策略、全域或局部範圍、缺 Cost 補測、有限 Interaction 及待完整驗證候選。Local Repair 仍須滿足全模型 Size / BOPs / 格式相容性限制，不得放寬 Hard Constraints。`LP_RELAXATION_REPAIR`、`PARETO_BEAM` 只是擴充規格，預設停用且未驗證；必須有具體 Adapter、測試證據與 Capability 啟用後才可用。

`search.solver_limits.time_limit_seconds`、`max_backend_calls` 等必要執行限制保持 `null` 待填；未解析前不可執行 Backend，不能當無限時間。工具上限同時受 Parent Grant 與剩餘 Experiment Walltime 限制。`mip_relative_gap` 僅是 Solver 參數，Proxy Objective / MIP Gap 均不保證最終 Accuracy / NLL。原研究實驗的 Size / BOPs 比例、樣本數與全域時間數值未改。

`max_backend_calls` 是整個 Experiment Run 所有 Search Backend 合計的呼叫上限，失敗及 Timeout 的已執行呼叫也計入；任務與子 Grant 只能分配更小額度，不能按 Backend 或角色倍增。`candidate_top_k` 必須解析成正的有限整數，才可執行 `PROPOSE_VALIDATION_CANDIDATES`，並受剩餘已授權 Validation 額度限制；此候選上限未決不必阻擋單純執行 MILP。

擴充 Backend 的方法專屬設定也保留 `null`：LP 的 Algorithm／Repair Algorithm 引用與 Repair Iteration 上限，Pareto 的 Algorithm、Beam Width、Archive Size、Max Expansions、Diversity／Metric 定義引用，均需在該 Backend 啟用前解析並驗證。未選用的擴充不阻擋 `MILP_HIGHS`。設定啟動與執行 Gate 均不補造缺失數值。

`SELECT_CANDIDATE_POOL`、`SELECT_SEARCH_STRATEGY`、`SELECT_INTERACTION_SCOPE`、`SELECT_SEARCH_SCOPE` 是本地 `runtime_search_plan_update`，更新版本化的 `SearchPlan` 前仍須驗證；它們不是每次都建立跨 Agent 請求。只有例如候選缺漏需要 Quantization Policy、缺 Cost 需要 Evaluation 時，Runtime 才建立相應 TaskRequest。

## 設定、任務與預算

角色政策是決策權限上限，不是工具可用性的證明：

```text
合法工具提案 = 角色政策上限 ∩ 實驗候選與限制 ∩ 已驗證能力
             ∩ Artifact 版本及前置條件 ∩ 剩餘資源可負擔的成本上界
可執行局部工具 = 合法工具提案 ∩ Runtime 已保留的有效 Parent / Child Grant
```

Coordinator 根據剩餘全域預算提出任務與資源申請；Budget Manager 核准、保留與結算。所有 Agent 的 `grant_budget` 都是 `false`。Specialist 可在已授權任務與 Parent Grant 內多輪自主；Runtime 可從已有授權額度分配子 Grant，不需每個局部動作再呼叫 Coordinator LLM。跨角色需求由正式 `ActionProposal` 形成 Runtime `TaskRequest` 狀態產物；它不是第二套 LLM 輸出格式。額外資源或目標改變才升級 Coordinator。

無工具副作用的 `RETURN` / `STOP` 及符合既有驗證條件的 `ACCEPT` 不要求預先持有 Grant；即使額度耗盡仍應可結束。LLM 預算不足時 Runtime 不再呼叫 LLM，依既定停止規則回傳 validated incumbent。Parent / Child Grant 不得對同一資源重複保留。

`null` 表示未決或需執行時解析，不表示無限、跳過驗證或任意預設值。模型 / 圖版本、剩餘預算、Grant、Risk / Cost / Quality、Incumbent 與工具產物屬動態 State，不回寫角色 YAML。`runtime.*` / `experiment.*` 及工具文件引用是語義契約，尚無解析器或可直接 import 的 URI。

原 `budgets.max_agent_steps: 40` 是整個 Run 全部有效角色共享的提案步數上限，Global、Local 及無效／被拒絕的 ActionProposal 都計入，不按角色數倍增。網路傳輸重試不額外增加提案步數，但受有限 `max_attempts`、全域時間與共享 Token／USD 預算約束；錯誤 Observation 後產生的新提案仍是新步數。各政策的 `max_local_steps: null` 在任務開始時解析成「已定義的任務上限與剩餘全域步數上限的較小值」；任務未另設值時仍受有限剩餘全域上限限制，無法解析即拒絕任務，絕不當成無限迴圈。

## OpenRouter 與 ReAct

`spec_metadata.llm_backend` 與四份 Role Policy 的 `references.llm_backend` 都指向同一個 Backend。`llm_backend.example.yaml` 的 `model_resolution.effective_role_resolution_ref` 決定實際角色集合，`budgets.shared_across_active_agents: true` 包含該 Run 的所有有效 Agent 與嘗試；模組沒有 LLM 預算或隱藏模型。

API Key 從 `OPENROUTER_API_KEY` 環境變數讀取；Model 先取非空 `OPENROUTER_MODEL`，否則取 `model_id`，啟動前須解析。各角色不得獨立 Model Override。OpenRouter 是 Chat Completions 傳輸及 Model / Provider 路由；ReAct 是本地 Observation → ActionProposal → Runtime 驗證 / 工具執行 → 新 Observation 控制迴圈。

第一階段 `stream: false`，只暴露 Native Function `submit_action`，其參數遵循正式 ActionProposal；`tool_choice: "auto"`，不送 `parallel_tool_calls`（2026-11-12 修正，見整合規格 §3）。本機數值 / Search / Compiler 工具不直接暴露給 OpenRouter。`parameters_schema_ref` 指向共用文件穩定錨點 `action-proposal-v02`，仍須建立並版本化具體 Schema。Native Tool / Tool Choice / Strict 支援須針對實際 Model / Provider 探測；`strict: null` 待明確解析，本地 Schema 驗證始終必做，不靜默退回一般文字 JSON。

`routing.require_parameters: true`、`allow_fallbacks: false` 是研究政策，非 OpenRouter 預設；映射 API `provider.require_parameters`、`provider.allow_fallbacks`，`provider_only` 映射 `provider.only`。關閉 Fallback 本身不保證每次使用同一 Provider，受控比較前須解析並驗證固定 Provider Slug 清單。

本地 `request.max_output_tokens` 映射 API `max_tokens`。請求 Output Token、Timeout、Attempts、全 Run LLM Token 與 USD 上限、退避政策均須啟動前解析；不補造數值，`null` 不當無限。有效角色共享同一上限，不能放寬。HTTP `429/502/503` 只在有限 Attempts、退避政策與剩餘預算內重試；`400/401/402/403/422` 不重試，`max_attempts` 包含初始請求。Schema / 動作錯誤形成 Observation，不當網路失敗自動重送。

HTTP 200 仍檢查 `error`、`choices[].error` 與 `finish_reason: error`。Usage 讀取回應的 `prompt_tokens`、`completion_tokens`、`total_tokens`、`cost`；Timeout 或缺可靠 Usage 時保留未知 Reservation 待對帳，不當零成本、不自動清帳。每個 Attempt 分別記錄，已 Commit 的本機工具副作用不可因 LLM 重試再次執行。本次未建立 Adapter 或呼叫 API。

## 可重現性

Run Manifest 保存解析後實驗設定、有效 Variant / Agent 與政策綁定、政策 / Prompt 雜湊版本、共同 Model、請求及實際 Provider、工具 / 程式版本、Capability 證據、資料切分 / Seed、資源使用及未知待對帳額度。Policy 與 Prompt 的候選動作必須一致，未驗證能力不得列入執行時 `allowed_actions`。
