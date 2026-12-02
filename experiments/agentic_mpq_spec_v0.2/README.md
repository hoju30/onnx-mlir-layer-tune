# Agentic Mixed-Precision PTQ：四 Agent 規格包

版本：`v0.2-split.3` · 日期：2026-11-12 · 狀態：研究規格、角色 Prompt 草案與設定範例

本規格與 [可執行實作](../agentic_mpq/README.md) 現在均位於 `onnx-mlir-layer-tune/experiments/`；數值與編譯工具重用相鄰的 [mixed_precision](../mixed_precision/)。已有 ResNet18、Qwen3 與 OLMoE 的 rule-policy 模型驗證；範圍與未完成項目見 [實作狀態](IMPLEMENTATION_STATUS.md)。搬移位置與歷史路徑相容性見 [目錄遷移紀錄](reports/repository_relocation_20261114.md)。

Transformer／MoE 的下一階段擴充見 [實作交接計畫](transformer_moe_extension_plan.md)，第一批目標為 Qwen3-0.6B 與 OLMoE-1B-7B；該文件是規劃稿，不表示對應 Agent 工具已完成。

**正式主架構是四個 active Agent：Coordinator、Quantization Policy、Evaluation Policy、Search。** Activation 與 Quantizer 合併為 Quantization Policy；Profiling 與 Compiler 改為程式模組。數值統計、量化、評估、求解與編譯由 Typed Tools 執行。

**四角色共用 OpenRouter 模型 `claude-sonnet-5-5`（OpenRouter ID `anthropic/claude-sonnet-5.5`），採分層 ReAct＋Typed Tools。** 專業角色在受授權子任務內可多輪自治；Coordinator 負責全域委派、資源提案與接受／停止，Runtime 每步檢查工具權限及 Grant。先讀 [整合規格](shared/openrouter_react.md) 及 [共用 Backend 範例](configs/llm_backend.example.yaml)；憑證、Timeout／Retry、Token／API Cost 上限待填。

本次是規格重構，未建立 Agent 程式、Loader 或驗證工具能力，沒有呼叫真實 API。原始 v0.2 Markdown 目前不在工作區；[source_manifest.json](source_manifest.json) 保留歷史來源與 Hash 紀錄，本次不宣稱重新核驗原檔。舊架構見 [split.2 歷史封存](archive/v0.2-split.2_seven_roles.zip) 及 [MIGRATION](MIGRATION.md)，不屬 active runtime。

## 先從哪裡讀

1. [整體 Workflow](workflow.md)：四角色 Ownership、程式模組、資料流程與分層自治。
2. [OpenRouter＋ReAct](shared/openrouter_react.md) 與 [共用契約與 Runtime](shared/contracts_and_runtime.md)：LLM 入口、控制流程、正式 ActionProposal、角色權限、預算與錯誤處理。
   - [TaskRequest／RETURN 結構化交接](shared/task_handoff.md)：2026-11-15 補充的交付條件、完成回報、自動結束與 Claude 實作驗收規格；同日已接入 Runtime（見實作狀態）。
3. 依工作內容閱讀下方 Agent 文件，再查看對應政策 YAML。
4. [實作與驗收](implementation_plan.md)、[研究與消融](research_plan.md)：安排工程里程碑與研究比較。

## 四個 active Agent

| Agent | 獨立規格與 Prompt 草案 | 可調政策範例 | 決策重點 |
|---|---|---|---|
| Coordinator／`coordinator` | [coordinator.md](agents/coordinator.md) | [coordinator.yaml](configs/agent_policies/coordinator.yaml) | 委派子任務、資源提案、全域接受／回滾／停止 |
| Quantization Policy／`quantization_policy` | [quantization_policy.md](agents/quantization_policy.md) | [quantization_policy.yaml](configs/agent_policies/quantization_policy.yaml) | 聯合選轉換與格式內量化設定，產生合法候選 |
| Evaluation Policy／`evaluation` | [evaluation.md](agents/evaluation.md) | [evaluation.yaml](configs/agent_policies/evaluation.yaml) | 診斷、追加取樣需求、自適應測量與可靠度 |
| Search／`search` | [search.md](agents/search.md) | [search.yaml](configs/agent_policies/search.yaml) | 候選池、缺成本補測協作、有限交互成本、全域／局部重搜 |

專業 Agent 在子任務、工具權限、局部步數及 Budget Grant 內多輪觀察／行動，完成後回傳產物或阻礙。Coordinator 不逐步代選專業工具；Policy／Prompt 不取代工具的真實計算。

## 程式模組

| 模組 | 規格 | 模組設定 | 責任與決策邊界 |
|---|---|---|---|
| Profiling | [profiling.md](modules/profiling.md) | [profiling.yaml](configs/modules/profiling.yaml) | 建圖、統計、取樣、Coverage；診斷與追加需求歸 Evaluation Policy，資源由 Runtime 授權 |
| Compiler | [compiler.md](modules/compiler.md) | [compiler.yaml](configs/modules/compiler.yaml) | 合法 Rewrite、QDQ、編譯與等價／Shape／Type 驗證；不自行改精度或接受最佳解 |

## 共用文件與設定

| 文件 | 維護內容 |
|---|---|
| [workflow.md](workflow.md) | 全域研究範圍、Ownership、工作案例與交付物 |
| [contracts_and_runtime.md](shared/contracts_and_runtime.md) | I/O、正式動作、預算、資料版本、Cache、ReAct |
| [task_handoff.md](shared/task_handoff.md) | 結構化 TaskRequest／TaskResult、RETURN 驗證、Prompt 與實作交接（2026-11-15 已實作） |
| [context_budget.md](shared/context_budget.md) | LLM 精簡觀測、按需查詢、scope 引用、有限歷史與大小預算（2026-11-16 實作交接；同日實作，審查的 4 項缺口已補修並通過離線測試；角色資料視圖與 BOUNDED live probe 未完成） |
| [openrouter_react.md](shared/openrouter_react.md) | OpenRouter 共用入口、ReAct 整合與失敗處理 |
| [tools_and_capabilities.md](shared/tools_and_capabilities.md) | Typed Tool 契約與能力驗證邊界 |
| [qhhg.md](shared/qhhg.md) | Graph Schema、建圖、Pattern、Annotation 與 Graph Tests |
| [implementation_plan.md](implementation_plan.md) | Pseudocode、目錄建議、里程碑、待決事項、驗收 |
| [research_plan.md](research_plan.md) | Baselines、消融、評估與待驗證研究假設 |
| [evaluation_spec.md](evaluation_spec.md) | H3 評估規格：評估集、四個比較對象、預算、指標、判定標準與實驗矩陣 |
| [configs/README.md](configs/README.md) | 設定層級、引用方式、null 與能力處理 |
| [experiment.example.yaml](configs/experiment.example.yaml) | 模型、資料、候選、品質／資源限制與全域預算 |
| [llm_backend.example.yaml](configs/llm_backend.example.yaml) | 四角色共用的 LLM 連線與推論政策範例，model_id 已指定 `claude-sonnet-5-5`，資源限制待填 |
| [capability_registry.example.yaml](configs/capability_registry.example.yaml) | 尚需實測探測的工具能力範例 |

## 維護與使用邊界

- 保留 §0–§26 章號與方法來源追蹤，現行敘述依本版更新；歷史架構從封存與 MIGRATION 查閱。共同契約集中維護。
- 候選方法被列在設定中不代表可執行；Runtime 仍須檢查實驗限制、已驗證能力、版本、前置條件與 Budget Grant。
- 剩餘預算、Cost Table、快取、當前最佳配置與工具結果屬執行狀態，寫入版本化 DB／Artifact Store。
- 四 Agent 是主方案；核心消融是 **4 vs 3**，三 Agent 將 Search 策略併 Coordinator，保留 Quantization／Evaluation Policy 及相同工具、資訊、合法候選全集與總預算，計入 LLM 通訊及重試成本。
- Global `RUN_SEARCH` 委派搜尋；Local `SOLVE_MILP` 使用 MILP＋HiGHS。`LP_RELAXATION_REPAIR`／`PARETO_BEAM` 待實作驗證後啟用，首階段只需一種可用 Backend（2026-11-13 起兩者已由 `RUN_SEARCH_BACKEND` 提供，屬啟發式，只保證可行；見實作狀態）。
- 既有研究示例數值沿用包內設定，不表示已在使用者環境驗證。
