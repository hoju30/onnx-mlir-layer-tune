# 第一階段：OpenRouter 與 ReAct 整合規格

[文件索引](../README.md) · [整體 Workflow](../workflow.md) · [共用 Runtime](contracts_and_runtime.md) · [Backend 設定範例](../configs/llm_backend.example.yaml)

版本：`v0.2-split.3` · 日期：2026-11-12

本節依使用者補充要求新增，split.3 依授權改為四 Agent MAS。**第一階段以 OpenRouter 作為 LLM API 入口，採 ReAct 作為控制策略；Coordinator、Quantization Policy、Evaluation Policy、Search 共用同一個明確指定的模型，各自依任務與角色 Prompt 作決策。** Coordinator 管全域迭代，三個專業 Agent 在已授權局部任務內可多輪自治，透過 Runtime 的任務需求與共享產物協作。Profiling、Compiler 及其他數值模組不呼叫 LLM。這是實作基準；交付仍是文件與設定範例，未建立 API Client、Schema Compiler 或執行付費 API 請求。

## 1. 元件分工與決策邊界

| 元件 | 第一階段責任 |
|---|---|
| OpenRouter Adapter | 呼叫選定模型，處理 HTTP／訊息／工具呼叫格式，回報 Token、費用及錯誤 |
| 共用 LLM＋角色 Prompt | 讀取受限 Observation，提出一個 `ActionProposal` |
| 四 Agent／Task Scheduler | 保存角色與局部任務狀態；在授權範圍內排程跨角色需求，等待外部結果時暫停任務 |
| ReAct Runtime | 組 Observation → 請求提案 → 驗證 → 執行工具 → 提交結果 → 下一輪 |
| Budget Manager | 分別保留與結算 LLM 請求資源及數值工具資源 |
| 本地 deterministic tools | Graph、Calibration Stats、BC／SQNR、OS+、Quantizer、MILP／HiGHS、Compiler 與品質評估 |

OpenRouter 的工具呼叫介面可讓模型提出函式呼叫；實際執行及回傳結果由 Client 負責。本研究將對外的控制工具收斂成 `submit_action`，其參數承載既有 ActionProposal；各數值／編譯工具由本地 Dispatcher 在驗證後呼叫。[OpenRouter Client Tools](https://openrouter.ai/docs/guides/features/tool-calling)

```mermaid
flowchart TD
    S[版本化 Experiment State] --> O[Observation Builder + 角色 Prompt]
    O --> B[保留本次 LLM 請求資源]
    B --> R[OpenRouter：共用模型]
    B -->|額度不足| H[Runtime 決定局部返回或全域停止]
    R --> P[submit_action：ActionProposal]
    P --> V{Schema / Role / Capability / Budget / Version}
    V -->|合法工具動作| G[保留工具 Budget Grant]
    G --> T[本地 Typed Tool 執行]
    T --> C[結果驗證 / 成本結算 / 原子提交]
    V -->|拒絕| E[Typed Rejection Observation]
    C --> S
    E --> S
    V -->|Global ACCEPT or ROLLBACK| C
    V -->|Local RETURN| L[結束局部任務並回報]
    L --> S
    V -->|Global STOP| F[輸出已驗證配置與報告]
    H -->|局部返回| L
    H -->|全域停止| F
```

所有模型提案都先通過 Schema、角色權限與狀態檢查；無工具的控制轉移不要求數值工具 Grant。`RETURN` 結束局部任務；Coordinator 的 `ACCEPT` 核准已驗證候選升為 Incumbent 後可繼續探索，`ROLLBACK` 回復狀態，`STOP` 才結束 Run。額度不足可由 Runtime 直接返回／停止，不再消耗 LLM。Incumbent 規則、資料切分與 Cache 失效維持[共用契約](contracts_and_runtime.md)。

## 2. 共用模型與連線設定

機器可讀設定集中於 [llm_backend.example.yaml](../configs/llm_backend.example.yaml)，由實驗 YAML 與四個 Agent 政策引用。各角色不另設 Provider 或模型覆寫；Profiling／Compiler 在模組設定中明定不啟用 LLM。

| 設定 | 規範 |
|---|---|
| API | 第一階段採 Chat Completions，`POST https://openrouter.ai/api/v1/chat/completions` |
| 驗證 | Adapter 從環境變數 `OPENROUTER_API_KEY` 讀取金鑰，轉為 Bearer Header；設定檔只記變數名稱 |
| 模型 | 從 `OPENROUTER_MODEL` 或設定中的 `model_id` 解析出完整模型 ID；不得省略而使用帳戶預設模型 |
| 共用策略 | 同一次實驗所有 active agents 使用同一個已解析的模型 ID；主方案為四 Agent；三 Agent 消融停用 Search 角色並由 Coordinator 接手搜尋策略。模型、Prompt、Provider 與生成參數寫入 Run Manifest |
| 解析規則 | 非空 `OPENROUTER_MODEL` 優先，未設時才取 `model_id`；啟動時記錄最終 ID、設定來源與請求值，避免來源變動未被追蹤 |
| 路由 | `require_parameters: true`、`allow_fallbacks: false` 是本研究初期政策；受控比較另外固定 Provider 範圍並記錄實際 Provider |
| 未決參數 | 模型 ID、Provider 範圍、生成參數及必要的 Token／費用／逾時／重試上限在執行前填妥；`null` 不代表無上限 |

端點與 Bearer 驗證依 OpenRouter API。模型 ID 在本規格中要求明填，屬本研究可重現性約束。[API Overview](https://openrouter.ai/docs/api_reference/overview)、[Authentication](https://openrouter.ai/docs/api_reference/authentication)

`provider.require_parameters` 會限制所選端點須支援請求參數，仍須驗證回應。`allow_fallbacks: false` 本身不保證固定唯一 Provider；受控比較應將 `routing.provider_only` 填成單一已確認的 Provider slug，映射至 API 的 `provider.only`。多個 slug 表示允許在清單內路由，不能宣稱 Provider 完全固定。[Provider Routing](https://openrouter.ai/docs/guides/routing/provider-selection)

## 3. ActionProposal 與 Function Calling 的對應

1. 正式控制 Payload 沿用[ActionProposal §25.4](contracts_and_runtime.md#action-proposal-v02)，使用 `requested_budget`／`on_failure`。
2. 對 OpenRouter 只註冊一個 Function Tool：`submit_action`。`function.parameters` 是該角色的 ActionProposal JSON Schema；`action` 限於本次 Runtime 算出的 `allowed_actions`。
3. 原 §25.4 的 JSON 是**資料範例，不是 JSON Schema**。實作前需將欄位整理成 `type/properties/required` 等正式 Schema，並建立各 Action 的參數驗證器。不能把 Markdown 內容或資料範例直接當成 `parameters`。
4. `tool_choice` 設為 `"auto"`，不送 `parallel_tool_calls`（2026-11-12 修正：共用模型拒絕強制指定工具，OpenRouter 上此模型的 endpoint 也都不支援 `parallel_tool_calls`）。Runtime 檢查回應恰好含一個完整的呼叫、名稱正確，且參數可解析與驗證；沒有呼叫或呼叫不合法時依第 6 點回報。
5. `strict` 是否可用須在選定模型與端點後探測；無論 Provider 是否支援嚴格 Schema，本地完整驗證都必做。不支援必要 Tool Calling 的模型不可用於此模式，也不無聲切換成自由文字解析。
6. 模型回傳一般文字、拒絕、截斷 JSON、錯誤工具名、多個呼叫或不合法參數時，回報具體失敗／拒絕 Observation。未經驗證的內容不觸發數值工具。

Chat Completions 的 `tool_choice` 選項與平行呼叫設定見 OpenRouter 文件；本研究使用 `"auto"`，並在送出前依探測結果確認參數受支援。[Tool Choice 與 Parallel Calls](https://openrouter.ai/docs/guides/features/tool-calling#tool-choice-configuration)

以下為**請求組裝偽程式**，`resolved`、`compile_action_schema` 與角色選取仍需實作，並非可直接執行的 Client：

```python
request_body = {
    "model": resolved.model_id,
    "messages": role_messages_with_bounded_observation,
    "stream": False,
    "max_tokens": resolved.request.max_output_tokens,
    "tools": [{
        "type": "function",
        "function": {
            "name": "submit_action",
            "description": "Submit one controlled ActionProposal for runtime validation.",
            "parameters": compile_action_schema(role, allowed_actions),
        },
    }],
    "tool_choice": "auto",
    "provider": {
        "require_parameters": True,
        "allow_fallbacks": False,
        "only": resolved.routing.provider_only,
    },
}
# strict 與生成參數只有在明確解析且通過能力檢查後才加入。
# 金鑰僅放 Authorization Header，不放 messages 或 request_body。
```

`parameters_schema_ref` 是來源規格的引用，不是 API 接受的檔案路徑。Adapter 需先產生實際 Schema object；本地鍵 `max_output_tokens` 映射為本 API 的 `max_tokens`。未決欄位須先解析，不能把必要參數的 `null` 原樣送出。

## 4. 一次 ReAct 迭代與訊息回饋

1. 讀取版本化 State、有效工具能力與當前角色，產生 Observation。只帶摘要／Artifact refs，不傳完整權重或 Calibration Activations。
2. 在呼叫 LLM **之前**，依輸入 Token、最大輸出與有效價格資料估計上界，由 Budget Manager 分配本次 LLM Token／費用／時間額度。若父任務 Grant 已涵蓋該資源，從父 Grant 扣用／拆分子額度；未涵蓋時才向全域保留。無可靠上界或無足夠額度時不發送請求，由 Runtime 執行 deterministic hard stop／局部返回，輸出已驗證 Incumbent（如尚無有效候選則明確回報）；不再呼叫 LLM 來取得 `STOP`。
3. 將角色 Prompt、Observation 與 `submit_action` Schema 送至 OpenRouter；驗證 HTTP 與回應內容，結算這次 LLM 用量。
4. 將呼叫參數轉為 ActionProposal，執行 Schema、權限、能力、版本、資料與預算檢查。`requested_budget` 仍是提案。
5. 若通過且需要工具，Budget Manager 確認**數值工具的額度**後由本地 Adapter 執行。Local 已有父任務 Grant 時，從該 Grant 扣用／拆子額度，不能因 Global／Local Action ID 不同而再次向全域保留。未被既有 Grant 涵蓋的資源才另行保留；父子 Grant 須有明確關聯，實際耗用只結算一次。
6. 驗證 ToolResult，原子提交 Artifact／Resource Usage／Invalidation 與候選資格；探索階段由 Coordinator 提出合法全域接受，Runtime 才能將通過 Compiler／固定 Validation／硬限制與品質比較的候選升為 Incumbent。
7. 需在同一角色任務繼續時，保留上一個 assistant `tool_calls`，以對應 `tool_call_id` 的 `role: tool` 訊息回報接受／拒絕／執行摘要，再附新 Observation。後續請求仍攜帶工具定義。角色切換由 Runtime 建立或恢復正確角色／task Context，避免混入其他角色的工具身份。
8. 跨角色需求由 Runtime 依 ActionProposal 建立 TaskRequest，不由 LLM 任意指定新身份。已授權範圍及父 Grant 內可排程／分子額度，額外預算或目標變更才升級 Coordinator。等待補測時暫停該任務，結果提交後恢復，不以 LLM 呼叫輪詢。詳見 [四 Agent 任務協定 §25.14](contracts_and_runtime.md#four-agent-task-protocol)。

工具回應訊息與持續攜帶 `tools` 的格式依 OpenRouter 文件；此處的雙階段資源保留及角色切換是本研究 Runtime 設計。[Client Tools 訊息回饋](https://openrouter.ai/docs/guides/features/tool-calling)

執行序列記錄 `decision_summary`、`reason_codes`、`evidence_refs`、參數、結果與成本。內部推理內容不作為實驗證據；若某模型要求透傳不透明的推理狀態，該模型必須另有經測試的 Adapter 政策，才能納入此版支援。

## 5. 逾時、重試與成本紀錄

| 情況 | 第一階段處理政策 |
|---|---|
| `400/401/402/403/422` | 回報設定、權限或資金／請求錯誤；不自動以相同請求重試 |
| `429/502/503` | 可在事先設定的 `max_attempts`、退避及總時限內重試；有 `Retry-After` 時遵守。若路由限制根本無匹配，停止而非持續重送 |
| 連線或讀取逾時 | 標記呼叫／費用狀態待確認；可能已被處理，不當作免費失敗。取得可對帳資訊並確認剩餘額度後才決定是否重試 |
| HTTP 200 但含錯誤 | 檢查頂層 `error`、`choices[].error` 與 `finish_reason`；有錯誤時不執行本地工具 |
| Action Schema／前置條件不合法 | 產生 Typed Rejection Observation；下一次模型決策算新的 LLM 呼叫，不作無成本網路重試 |
| 本地工具已提交成功 | 不因後續 LLM／網路失敗重跑同一副作用；使用既有 Action Idempotency 與 State 恢復 |

上述 HTTP 狀態及錯誤檢查依官方文件，是否重試及次數是本研究有限重試政策。所有等待、失敗與重試計入實驗 Wall-clock。[Errors and Debugging](https://openrouter.ai/docs/api_reference/errors-and-debugging)

非 Streaming 的 Chat Completions 用量由回應自動提供；讀取 `usage.prompt_tokens`、`completion_tokens`、`total_tokens` 與可用的 `cost`／細項。保留回應 ID，必要時以 `GET /api/v1/generation?id=...` 補查 Generation 用量及費用。[Usage Accounting](https://openrouter.ai/docs/cookbook/administration/usage-accounting)、[Generation Metadata](https://openrouter.ai/docs/api/api-reference/generations/get-request-&-usage-metadata-for-a-generation)

API 費用欄位與幣別／Credit 語義應依該版 API 保存；換算或預估美元成本需有來源與版本。費用或用量缺失標為 `UNKNOWN/PENDING_RECONCILIATION`，不填 0；未對帳的預留仍佔用可用額度。四個 Agent、跨角色協作及全部重試共用一次實驗的 LLM 預算，不將上限按角色倍增。

每次呼叫至少記錄 Run／Step／Role、LLM request ID、Action ID（如有）、Attempt、請求與回應模型 ID、實際 Provider、Prompt／Policy／Schema Hash、已解析生成參數、開始／結束時間、HTTP／應用錯誤、Token、費用值／單位／來源及待對帳狀態。Key 與 Authorization Header 不進 Trace。

## 6. 啟動前必填與驗收

- **必填／解析**：API Key 環境變數可用、模型 ID、Provider 限制、最大輸出 Token、請求逾時、有限重試次數、退避策略、全域 LLM Token／費用上限；生成參數須有明確值或記錄使用的 Provider 預設。
- **能力確認**：所選模型與 Provider 支援指定工具選取及單呼叫政策；Action Schema 能編譯，Action 專屬參數驗證器存在。OpenRouter 連線能力與量化工具 Capability 分別檢查。
- **無網路驗收**：Mock 單一合法呼叫、錯誤／多重呼叫、HTTP 200 內嵌錯誤、429／503、逾時待對帳、費用不足、角色越權及既有工具動作恢復；另確認 active agents 恰為四個、模組不進模型路由、局部多步不重複保留預算，以及 Search→Evaluation 補測後恢復的任務軌跡。
- **實際連線驗收**：完成前述設定及 Mock 驗收後，才安排有明確預算的最小 API Smoke Test，保存實際模型／Provider／用量；這次文件更新未執行此測試。
- **研究比較**：以四 Agent 為主方案，三 Agent 僅將 Search 策略併 Coordinator；Rule-based／Single-Agent 可另作基準。各組使用相同資訊、工具、合法候選全集、資料與總預算；LLM 組記錄同一模型、Provider 與生成設定，協作／重試額外成本全部計入。Rule-based 的 LLM 用量為 0，其他總成本仍照實報告。

角色 Ownership 依 split.3 四 Agent 分工更新；MILP／HiGHS 基準、Symmetric／Signed／Static、資料隔離、OS+ 合法性及驗證後才能更新 Incumbent 等約束持續適用。LP＋repair／Pareto 搜尋須先有具體工具與能力驗證，才能成為 Search 的可用選項；不影響 OpenRouter 的單一 `submit_action` 介面。
