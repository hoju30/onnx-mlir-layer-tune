# Agent 輸入大小控制：實作交接

日期：2026-11-16 · 目標介面：`agentic-mpq-context/1` · 狀態：**設計與 Claude 實作交接，尚未實作**。

> **2026-11-16 狀態補記**：C0–C4 已由 Claude 實作，並通過離線驗收；結果與限制見[實作狀態](../IMPLEMENTATION_STATUS.md)的「Agent 輸入大小控制：實作完成」一節。BOUNDED 歷史的 live probe 與 live run 都還沒執行，要等 API key。上一行的「尚未實作」保留為交接當時的紀錄。

> **2026-11-16 審查後補記**：[審查報告](../reports/context_budget_review_20261116.md)指出的 4 項缺口已補修：APPEND_ONLY 的 request 上限、resume 時的 action ID、READ_EVIDENCE 的完整回覆大小，以及未解失敗的保存與查詢（`task_failures`）。上面所說的「通過離線驗收」只代表主流程已接入；§3.2 的角色資料視圖與 BOUNDED live probe 尚未完成。詳見實作狀態的「Context 審查報告的處理」一節。

此文件以已實作並補修的 [TaskRequest／TaskResult](task_handoff.md) 為基礎。保留 Shared State、父子任務與原有數值工具，在送入 LLM 前建立有限大小的資料視圖，並控制累積歷史。程式仍交由 Claude 實作。

## 1. 已確認的起點與目標

本次重跑 `test_task_handoff.BindingTests`：3 項通過，確認成本表的 pool 綁定與 refresh 背景 candidate 補修。沒有重跑全部 202 項測試；完整結果見 [實作狀態](../IMPLEMENTATION_STATUS.md)。

目前膨脹來源：

- `Runtime.observation()` 為 Search／Evaluation 展開完整成本表，Search 另取得完整 allocation；多個同版本產物及 evidence index 也一起送入。
- `targets`、`allocation_sites`、pool 的 site 清單可能重複。MoE 的數千個 site ID 也會占用輸入；要求 LLM 在 action 中重寫整份 ID 清單則會占用輸出。
- `OpenRouterBackend.propose()` 每輪把完整 observation 追加到同一 `(role, task_id)` 的 history，`_body()` 送出整份 history。先前快照、工具結果與工具說明會重複累積。
- 現有 `READ_EVIDENCE` 支援 sites／fields 篩選及 20,000 字元上限，但不是通用的成本表／配置查詢介面。

完成後，每次請求須可回答：哪些資料被提供、哪些被省略、如何取回、使用哪個版本、完整 request 有多大。以實際送出內容判定上限，不能只限制 observation 而忽略歷史、工具 schema 與工具結果。

**不變條件**：solver／量測工具讀取完整原始資料；不裁切合法候選全集、不把未知成本當零、不變更量化方法、資料 split、硬限制、Grant 或模型配置。壓縮的是 LLM 的觀測與歷史。完整產物仍由 Artifact Store 保存。

## 2. 程式切分與流程

新增一個純程式模組 `context.py`，集中管理下列功能；不要把規則散落到四份 Prompt：

| 元件 | 責任 |
|---|---|
| `ContextProjector` | 從 State、當前 Task 與已驗證的引用建立精簡 observation；不得寫入量測或變更任務範圍 |
| `ContextReader` | 依已登錄 ID 查詢產物／索引／scope，處理欄位、site 篩選與分頁 |
| `HistoryManager` | 保存完整回合，組裝有限大小的 request history 與結構化工作紀錄 |
| `ContextSizer` | 統計最終 messages＋tools 大小、各區塊占比與 token 估算，與 LLMLedger 共用估算口徑 |

流程：Shared State → 精簡 observation → 組裝歷史 → 大小檢查 → LLM 預算預留 → API → Runtime 執行／驗證 → 保存完整產物 → 有限大小的工具回覆。

`FULL` 保留舊觀測／歷史，作為對照；`COMPACT` 啟用此文件。兩種模式的工具與授權範圍相同。新設定與 context 版本寫入 manifest；不得靜默改寫舊 run 的模式。

## 3. 精簡 observation

### 3.1 每輪必須保留的內容

- 角色、task／parent ID、原 TaskRequest 的 objective、expected_outputs、Runtime 解析後的 subject_refs／runtime_bindings、版本與重用政策。
- 當前模型／calibration／quantizer／range／backend／route context，以及固定 validation split／metric；只包含該模型實際適用的欄位。
- 全域品質與資源限制、剩餘 Grant、全域與局部步數、當輪 allowed_actions。
- incumbent 的品質與資源摘要；即使 incumbent 屬於先前模型，仍保留有標示版本的比較資訊。
- 本任務的完成預覽、必要成果引用、未解阻礙；最近相關的錯誤及下一個直接依賴任務的結果。
- 目前可用的讀取工具、資料省略標記及查詢入口。

上述內容是保留區。超過硬上限時回可診斷的錯誤，不能靠刪掉交付條件、版本或硬限制來繼續。

完成預覽不必展開所有歷史匹配成果，但需保留足夠引用，使 agent 能構造符合 min_count／reuse_policy／coverage_policy 的 RETURN；未知成本限制亦須可見。若候選引用需查詢，須明示尚未展開，不能用空陣列假裝沒有成果。

### 3.2 依角色提供預設摘要

| 角色 | 預設展開 | 完整資料取得方式 |
|---|---|---|
| Coordinator | 直接子任務狀態、待編譯／待驗證候選、品質／資源比較、阻礙 | 候選／報告查詢 |
| Quantization | 指定 targets 的相關統計摘要、目前量化器、合法方法、異常與 coverage | 指定 site 的統計與 pool 查詢 |
| Evaluation | 指定 pool／candidate、所需量測、coverage 與缺值摘要 | 指定成本表列／證據查詢 |
| Search | 可用 table 的方法、單位、context、coverage、未知數量，候選的資源／品質摘要 | 指定成本列、allocation 與 interaction 查詢 |

先以 task 的輸入引用、已綁定 subject_refs、當前 scope 與版本選取資料，再加入有證據的直接依賴。相關的 QHHG 邊界／跨層交互不能只因不在局部 target 清單就被靜默隱藏；記錄依賴來源，讀取權限與可修改 targets 分開處理。

成本表摘要至少含 `table_id`、method、cost_unit、context_id、quantizer／pool 綁定、calibration、背景 candidate／route context（適用時）、總需求選項數、已知／未知／缺列數及可查詢引用。coverage 以已綁定 pool 與 task targets 計算，沿用補修後的規則。

候選摘要保留 candidate_id、版本、size_bytes、BOPs、品質與 validation_ref、編譯狀態、格式計數、搜尋來源引用；完整 allocation 不預設展開。

索引最多顯示設定筆數，固定排序並提供 `total_count`、`has_more`、`next_cursor`。當前任務明確指定的輸入／必要成果與 incumbent 不因排序而被排除。被省略的選項仍在原始資料中，可分頁查詢；不能用 top-k 摘要偷偷變成 top-k 搜尋空間。

### 3.3 共用工具說明

TaskRequest／RETURN 的共通欄位只說明一次；每個委派動作只列出接收角色、允許成果種類及差異。各回合仍更新 allowed_actions、成本與前置條件。

記錄 `guide_revision`。新任務、歷史整理後的 request 或工具定義改變時，必須提供完整的當前共通契約與必要工具說明；不能讓模型持有引用卻無法找到格式定義。先實作文字去重，再考慮只傳說明差異。

## 4. 大型 target 範圍：scope 引用

只縮成本表仍會留下數千個 site ID。COMPACT 模式應由 Runtime 提供：

```json
{
  "target_scope": {
    "ref": "scope:example",
    "total_count": 3072,
    "sample_ids": ["site:example"],
    "has_more": true
  }
}
```

此為格式示例，ID／數量非實際量測。scope 引用綁定 run、task、版本及排序後的完整 target 清單；不是可執行字串或任意路徑。查詢 scope 可取得所有 ID，但不要求每次都先列完。

ActionProposal 保留必填的 `targets` 陣列，新增可選 `target_scope_ref`：

- `targets` 非空時不得同時提供 scope ref；既有明列 ID 的方式仍可用。
- 使用 scope ref 時 `targets: []`，Runtime 在驗證／工具執行前展開為明確 targets；空 targets 且沒有 scope ref 的既有語義不變。
- 只接受屬於目前 task、版本有效且不超出其授權 targets 的 scope。先支援整個 task 的 scope；局部範圍可明列 ID，不必立即增加 LLM 自訂集合語言。
- 保存原始 proposal、scope ref 與解析結果；冪等鍵以原始提案為準，相同已提交 action 的 replay 回原結果，不能因當前 scope 改變而重算。
- backend validator／submit_action schema、contracts.validate_action、Runtime、RulePolicy 與 Prompt 必須一起更新。工具仍收到原來的明確 targets，不修改數值 adapter 介面。

TaskRequest 仍保存完整授權範圍。只有送往 LLM 的 view 使用 scope ref；不得把原 TaskRequest 的 targets 原地縮成 sample_ids。

## 5. 按需查詢：新增 READ_CONTEXT 控制動作

沿用唯一入口 submit_action，不另開第二個 function-call 通道。READ_CONTEXT 是 Runtime 的唯讀控制動作，不屬於昂貴數值工具。

| arguments 欄位 | 要求 |
|---|---|
| `resource` | 必填：`cost_tables`、`candidate_pools`、`candidates`、`evidence_index`、`task_results`、`targets` |
| `id` | 選填，已登錄物件／scope ID；省略表示列出該種類索引，targets 必須指定 scope ID |
| `sites` | 選填，限定讀取的已知 site 清單；只適用有 site 資料的物件 |
| `fields` | 選填，每種 resource 定義允許欄位，不接受任意 expression／SQL／路徑 |
| `cursor` | 選填，不透明分頁標記；綁定查詢條件、物件內容或索引快照 |
| `limit` | 正整數，預設 16、上限 64；還須符合字元上限 |

語義示例（只有 READ_CONTEXT.arguments）：

```json
{
  "resource": "cost_tables",
  "id": "table:example",
  "sites": ["site:example"],
  "fields": ["costs"],
  "limit": 16
}
```

Runtime 以可見性、來源與版本規則解析引用。回覆須含物件引用／版本、scope 或篩選範圍、實際資料、total_count、has_more、next_cursor；明確區分數值為 null、欄位缺失及資料未展開。不要把未展開欄位設成 null。

索引改變而使 cursor 失效時，回小型 `STALE_CURSOR` 結果，要求由最新索引重查。單筆資料仍超限時回 `CONTEXT_READ_TOO_LARGE` 與可用欄位／篩選提示；不直接截斷 JSON 或數值。

READ_EVIDENCE 保留並共用讀取／大小限制邏輯。READ_CONTEXT 不扣數值工具、solver 或 full-evaluation 次數，但每次仍占一個 agent step；由 LLM 提出時照常計入該輪 LLM 成本。不要以背景輪詢或隱藏 LLM 呼叫完成查詢。

## 6. 歷史管理：完整回合與有限 request view

### 6.1 第一版採程式生成紀錄

每個 `(role, task_id)` 的回合包含當輪 observation、原 assistant 回覆、所有對應 tool-call ID／tool response、結果引用與結算狀態。原始內容可追溯；組裝給 LLM 的 request view 與完整歷史分開。

工作紀錄從已提交狀態及事件產生：已完成 requirements、目前產物引用、嘗試過的方法與失敗原因、待處理依賴、最後的 decision_summary／建議及其來源。未證實的判斷明確標為假設，不升格為數值證據。第一版不額外呼叫 LLM 摘要，不要求輸出完整思考過程。

新 request 的順序：角色規則／共通契約 → 結構化工作紀錄 → 保留的近期完整回合 → 最新精簡 observation。當前版本與預算以最後的 Runtime observation 為準。工具結果到達後，至少保留最後一組完整互動，讓 agent 能讀到剛查詢或執行的結果。

### 6.2 保留工具協定與 reasoning_details

目前設定為 `preserve_reasoning_details: true`。不得為縮短 context 而修改、截斷、摘要或重排保留下來的 reasoning_details，也不能留下沒有配對結果的 tool call。OpenRouter 對工具使用時的 reasoning blocks 有原樣保留要求，見 [官方文件](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens#preserving-reasoning)。

只在 `_pending` 已清空、工具結果已記錄且用量已結算的邊界整理歷史。保留的 assistant／tool 回合原樣複製；較舊的完整回合改由工作紀錄及 artifact refs 表示。歷史整理不重設 task ID、Grant、步數或重試計數。

若最小的合法工具互動仍無法放入上限，回報 context 預算不足，不擅自省掉必須重播的 provider 區塊。新 request 組裝策略需通過 fake transport 的配對測試，live 啟用前沿用既有 probe 流程，另驗證歷史整理後的工具往返。probe 紀錄應綁定 context／history 模式；既有只測 append-only 的紀錄不能宣稱覆蓋新模式。

持久化時保存足以重建工作紀錄、近期完整互動與分頁進度的資料，仍以 `(role, task_id)` 分開。既有 ledger 保持只記 metadata／用量；必要的歷史 artifact 走既有受控儲存，不把 API key 或原始 provider 區塊寫入一般報告。若 resume 遇到未結算呼叫，沿用現有 reconciliation 行為。

### 6.3 工具回覆也需有限大小

完整工具結果先提交至 Artifact Store。送入 Backend 的 tool response 可由程式投影為 status、核心數值、error／message、版本與產物引用；數值取自原結果，不由 LLM 改寫。對 READ_CONTEXT／READ_EVIDENCE，需保留實際要求的查詢資料，不能再次縮成只有引用而讓 agent 永遠讀不到內容。

RETURN 的結果仍回給提出 RETURN 的原 `(role, task_id)`；父任務透過下一輪 observation 取得 TaskResult。這條配對規則不因歷史整理而改變。

## 7. 大小上限與費用計算

建議設定範例，**僅為第一輪工程起點，不是模型實際 context window 或效能保證**；不要直接改寫現有 live 設定：

```json
{
  "context": {
    "version": "agentic-mpq-context/1",
    "mode": "COMPACT",
    "history_mode": "BOUNDED",
    "max_request_characters": 96000,
    "max_observation_characters": 36000,
    "max_tool_result_characters": 12000,
    "max_completed_turns": 6,
    "max_catalog_items": 16,
    "max_query_items": 64
  }
}
```

第一版硬上限採可直接計算的序列化字元數；最終 request 的計量口徑固定為現有 Backend 的 `len(json.dumps(messages)) + len(json.dumps(tools))`，使用相同序列化選項。observation／tool-result 上限只是子項限制，不能取代完整 request 檢查。

目前 LLMLedger 以字元估算 token；此估算不是所有語言／provider 都精確的 tokenizer。須記錄 estimator 版本與估算值，取得 API usage 時另存真實 prompt tokens，不能把字元縮減百分比直接稱為 token／費用縮減百分比。若已有經驗證的模型輸入上限與 tokenizer，再加入 token 門檻，並為輸出、schema 及協定開銷預留空間。

超限處理順序：

1. 移除可查詢的詳細列，縮減一般索引頁／異常示例；保留保留區與查詢入口。
2. 減少較舊的完整回合，用結構化紀錄承接；保留最後一組需要回覆的工具互動。
3. 再序列化完整 messages＋tools，確認符合上限後，才呼叫 `before_attempt()` 預留 LLM 預算。
4. 最小合法 request 仍超限，回 `CONTEXT_BUDGET_EXCEEDED`。局部任務沿用 `_end_task` 寫 TaskResult，根任務 hard stop，附各區塊大小與限制；不送 API、不冒記一次 LLM 呼叫。

Runtime.run 的 observation 建置與 Backend 準備步驟都要能接住這個錯誤，不能因 observation 在 try 區塊外而直接崩潰。已有成果依相同完成檢查標示 COMPLETED／PARTIAL／BLOCKED，實際 termination_reason 另保存。

重試使用同一份已準備 request，不再重複追加 observation；每次真正 API attempt 仍照既有規則各自授權／結算。新的 request metadata 必須反映縮減後的實際內容，不能沿用完整歷史的舊大小而造成錯誤預留。

## 8. 相容性、Prompt 與 RulePolicy

- 四／三／單 Agent 共用相同查詢能力與 context 規則；單 Agent 可取得各職責所需資訊，但同樣受 request 大小限制。
- RulePolicy 在 COMPACT 模式使用同一份 view 與 READ_CONTEXT／scope 介面；不得私讀完整 State，否則與 LLM 的資訊條件不同。索引分頁後不得把第一頁當全集；必要時維護帶版本的查詢結果快取，或使用同樣提供給 LLM 的明確聚合資訊。
- Scope ref 擴充同步更新 `_basic_action`、validate_action、schema、Runtime 展開及測試 helper。舊版 targets 清單仍有效；新模式與 action schema／Prompt 版本寫入 manifest。
- Prompt 明確說明：省略不等於不存在，null 不等於零；缺少決策資料時查詢；工具仍處理全量數據；已拒絕的同版本動作避免原樣重試。
- 新增查詢可能增加步數。沿用同一全域／局部上限，不能在比較時偷偷多給 COMPACT 模式預算。
- 先完成可觀測性與查詢，最後切換預設。若只完成 observation 縮減而尚未完成歷史限制，狀態應標為「單輪縮減」，不能宣稱長任務已不會膨脹。

## 9. Claude 的實作順序

| 階段 | 修改位置 | 交付 |
|---|---|---|
| C0：量測 | [backend.py](../../agentic_mpq/src/agentic_mpq/backend.py)、[live.py](../../agentic_mpq/src/agentic_mpq/live.py) | 各區塊字元／token 估算、最終 request 大小、actual usage；尚不改行為 |
| C1：查詢與 scope | 新 context.py、[contracts.py](../../agentic_mpq/src/agentic_mpq/contracts.py)、[runtime.py](../../agentic_mpq/src/agentic_mpq/runtime.py)、backend.py | READ_CONTEXT、分頁、scope 展開、同一來源／版本驗證 |
| C2：精簡視圖 | runtime.py、[problems.py](../../agentic_mpq/src/agentic_mpq/problems.py)、[policies.py](../../agentic_mpq/src/agentic_mpq/policies.py) | 角色／任務 view、coverage 摘要、完整資料可取回、RulePolicy 對齊 |
| C3：有限歷史 | context.py、backend.py、[storage.py](../../agentic_mpq/src/agentic_mpq/storage.py)、live.py | 完整回合與工作紀錄、request 上限、resume、正確費用計算與 history probe |
| C4：驗收與啟用 | [config.py](../../agentic_mpq/src/agentic_mpq/config.py)、[cli.py](../../agentic_mpq/src/agentic_mpq/cli.py)、tests、Prompt／設定文件 | FULL／COMPACT 對照、設定／manifest 版本、離線驗收報告；live 機制沿用既有授權流程 |

可新增 `tests/test_context.py`、`tests/test_context_reader.py`、`tests/test_context_history.py`，並擴充現有 backend／budget／task handoff 測試。歷史與讀取若需共用工具函式，可放 context.py，不要求另引入 agent framework 或訊息中介服務。

## 10. 驗收與實驗

| 驗收項目 | 必須證明 |
|---|---|
| 完整性 | 原始 pool／table／allocation／模型產物的內容 hash 不變；solver 接收完整候選與精確值 |
| 查詢可達性 | 省略的每一筆資料可查回；分頁無重複／遺失；缺列、null、未展開各自可區別 |
| Scope | 範圍引用正確展開；過期／外任務／超出授權的 scope 被拒；空 targets 的舊語義不變 |
| 修補不回歸 | 缺少候選成本、錯誤 refresh 背景仍被拒；view／摘要不改寫已解析的綁定 |
| 輸入上限 | 不同角色與長任務的每次最終 request 都符合上限，包含 tool schema、reasoning_details 及工具回覆；保留區過大時有明確結案 |
| 工具協定 | 工具呼叫與結果一一配對，保留的 provider 區塊不變；pending 期間不整理歷史；巢狀 RETURN 配對不變 |
| 決策記憶 | 已嘗試方法、失敗原因、未解項目與成果引用在歷史縮減／resume 後仍可用 |
| 費用與重試 | 縮減後大小進入同一預留／結算流程；未送出的 request 不計 API 消耗；重試不重複追加 observation |
| 變體 | FULL／COMPACT 的 rule 閉環及三種 agent 變體均遵守相同工具、資料與資源限制；必要查詢步數如實計入 |

先用小型、dense 規模與 MoE 規模的 synthetic state 做 context benchmark，包含大量 site／多張表／多個候選與長歷史，不執行模型或付費 API。記錄 fixture 尺寸與模式，不能把這些結果當成量化品質成果。

報告至少列出每角色 request 字元與估算 token 的中位數／高分位／最大值、區塊占比、查詢與歷史整理次數、呼叫次數、被拒動作及 context 上限結案數。後續有 live 資料再加入實際 prompt tokens、總費用、LLM／工具耗時與最終 validation 品質。

在相同工具、模型、資料、初始狀態與總預算下比較 FULL／COMPACT；按需查詢可能增加 LLM 輪數，因此需同時計算全 run 成本。先固定四角色比較 context 策略，再做角色數量消融，以免混淆效果來源。

研究依據：Anthropic 討論了以引用按需讀取資料、整理長期歷史，以及過度壓縮可能遺失資訊的取捨；本文件的欄位、上限與工程階段是針對此專案的設計，並非該文提供的既定配置。[原文](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)
