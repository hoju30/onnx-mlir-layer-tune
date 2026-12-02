# 結構化 TaskRequest 與 RETURN 交接規格

日期：2026-11-15 · 契約版本：`agentic-mpq-task/1` · 狀態：**已接入 Runtime（2026-11-15，驗收紀錄見 [實作狀態](../IMPLEMENTATION_STATUS.md)）**。撰寫時的狀態為「實作交接規格，Runtime 尚未實作」，下文保留原規格內容；審查後補充的綁定規則見 §2 末尾。

本文件補充 [共用契約 §25.14](contracts_and_runtime.md#four-agent-task-protocol)，供 Claude 實作。下列新欄位與驗收條件是目標介面，不能直接傳給目前程式。工程完成後，應同步更新 [實作狀態](../IMPLEMENTATION_STATUS.md) 並附上測試結果。

## 1. 目的與目前缺口

父 agent 必須能確認「交辦什麼、完成多少、成果在哪裡、為何未完成」，再決定後續行動。每次仍只透過 `submit_action` 提交一個 ActionProposal；TaskRequest 與 TaskResult 是 Runtime 建立的狀態產物，不增加第二種 LLM 控制通道。

截至本次查核，實作為：

| 位置 | 現況 | 本次要求 |
|---|---|---|
| `_delegate()` | 僅接受 `max_local_steps`；以 `decision_summary` 當子任務 `request` | 增加明確輸入引用與可檢查的交付條件 |
| `_control("RETURN")` | 只接受空 `arguments`，回傳 `RETURNED` 與 task ID | 接收結構化回報，驗證後建立 TaskResult |
| `_end_task()` | 回傳 `TASK_ENDED` 與終止原因 | 自動產生相同 TaskResult，不額外呼叫 LLM |
| `hard_stop()` | 關閉子 Grant、移除 task stack | 由內向外完成各子任務的回報與資源結算 |
| `observation()` | 共享成果與最近三筆結果；沒有子任務回報索引 | 父任務能取得子任務的狀態、成果與未解項目 |

保留既有工具能力、模型配置、數值計算及四／三／單 agent 變體。這次不新增量化演算法，不要求回傳完整思考過程；`decision_summary` 只提供簡短決策依據。

## 2. 委派：ActionProposal → TaskRequest

委派動作的 `arguments` 改為以下欄位，其他欄位拒絕：

| 欄位 | 型別／要求 | 說明 |
|---|---|---|
| `max_local_steps` | 可省略的正整數 | 沿用 Runtime 的局部及全域上限 |
| `task_request` | 必填 TaskSpec | 以下四個欄位；不是完整的 Runtime TaskRequest |

TaskSpec：

| 欄位 | 型別／要求 | 說明 |
|---|---|---|
| `objective` | 1–1000 字元字串 | 清楚描述交辦目標，不能靠它授予工具或預算權限 |
| `input_refs` | ArtifactRef 陣列，最多 64 筆 | 明確指定 pool、table、candidate 等輸入；無輸入時可為空 |
| `expected_outputs` | OutputRequirement 陣列，1–16 筆 | 由 Runtime 檢查的交付條件，`key` 不重複 |
| `version_policy` | `PINNED` 或 `ALLOW_MODEL_TRANSFORM` | 一般任務使用 PINNED，欄位必填；後者僅允許 `TUNE_QUANTIZER` 使用 |

ArtifactRef 固定為 `{"kind": "pool", "id": "<已登錄 ID>"}`，不接受任意檔案路徑。`kind` 限定 `model`、`pool`、`cost_table`、`candidate`、`validation`、`evidence`。`model/pool/cost_table/candidate` 使用現有物件 ID；`validation/evidence` 使用已提交結果的 Artifact Store ref。Runtime 提供型別化引用索引，並驗證 ID、hash、來源與上下文，不靠 ID 前綴猜型別。

OutputRequirement 共有必填欄位：

- `key`：1–64 字元字串，任務內唯一。
- `kind`：與 ArtifactRef 相同的種類。
- `min_count`：1–64 的整數；同一條件內，同一成果不能重複計數。各條件的 min_count 合計不得超過 64，避免要求超出 RETURN 引用上限的交付量。
- `subject_refs`：ArtifactRef 陣列，最多 64 筆；指定成果對應的 pool／candidate／table 等，且必須包含於 `input_refs`。無指定上游物件時可為空，但仍受任務 targets 與版本限制。
- `reuse_policy`：`TASK_OUTPUT` 或 `ALLOW_INPUT`。前者要求本任務／其子任務提交的成果；後者另允許重用明列的 input_refs。既有工具的有效快取命中可依提交紀錄算 TASK_OUTPUT，不強迫重算數值。

每種成果的額外欄位與完成條件：

| kind | 額外欄位 | Runtime 檢查 |
|---|---|---|
| `model` | 無 | 已登錄模型版本、轉換來源與 FP 等價驗證；原始模型重用須明示為輸入，不強迫執行 OS+ |
| `pool` | 無 | 已提交且通過 `validate_pool`；涵蓋任務 targets，量化器／range／模型版本一致 |
| `cost_table` | 必填 `coverage_policy`：`REQUIRE_KNOWN`／`ALLOW_UNKNOWN`；可選 `methods`：非空方法名稱陣列 | 已提交且通過 `validate_table`，對應指定 pool／quantizer／scope／context；若給 methods，僅接受其中方法 |
| `candidate` | 無 | 已登錄且 allocation 通過硬限制檢查，對應指定 pool／table；不要求已編譯或已驗證品質 |
| `validation` | 無 | 必須指定 candidate；編譯已驗證，量測綁定該候選、固定 validation split、設定的 metric 與 quality route mode |
| `evidence` | 必填 `actions`：非空工具動作名稱陣列 | 指定工具已提交成功證據，targets／輸入／版本吻合；一般錯誤訊息不能充當成功產物 |

`REQUIRE_KNOWN` 要求任務範圍內、指定 pool 的所需選項都有合法已知成本。`ALLOW_UNKNOWN` 允許工具明確標示未知值，但必須回報缺 coverage 的位置作為限制；未知成本仍不可當 0。methods／actions 依該模型實際登錄能力驗證，不能藉契約啟用不可用方法。

Runtime 對 TaskSpec 驗證成功後，建立不可由 agent 改寫的 TaskRequest：`schema_version`、`task_id`、`parent_task_id`、`issuer_role`、`role`、`delegated_action`、`targets`、`grant_id`、`granted_budget`、`max_steps`、`versions_at_start`、`task_spec`。版本／context 記錄包含適用的 model、graph、calibration、quantizer、range、backend 與 MoE routes；固定 validation split 取自實驗設定。

角色由現有 `DELEGATIONS` 決定；targets 不得超過父任務；子 Grant 從父 Grant 拆分。子任務進一步委派時，沿用父任務版本及資料用途限制，不能以新 TaskSpec 放寬權限。

### 各委派動作的交付條件

| 委派動作 | 接收角色 | 可要求的主要交付 |
|---|---|---|
| `TUNE_QUANTIZER` | quantization_policy | pool；需要轉換時可加 model |
| `REQUEST_ESTIMATE` | evaluation | cost_table；可另要求診斷 evidence |
| `RUN_SEARCH` | search | candidate；若要多個不同配置，明訂 `min_count` |
| `REQUEST_FULL_EVAL` | evaluation | validation，明訂 candidate 輸入 |
| `REQUEST_PAIRWISE` | evaluation | 由 `ESTIMATE_PAIR` 或 `ESTIMATE_BLOCK` 產生的 evidence／對應成本產物，依工具實際 commit 型別要求 |
| `REQUEST_REFRESH` | evaluation | `cost_table`，明訂背景 candidate 與原表輸入 |
| `PROFILE_MORE`／`EXTEND_CALIBRATION` | evaluation | 已登錄的 profiling／calibration 工具 evidence；工具不可用時不得建立可執行任務 |
| `REQUEST_MEASUREMENT` | evaluation | quantization_policy 指定的 cost_table、validation 或 evidence |

**2026-11-15 審查後補充（[reports/task_handoff_review_20261115.md](../reports/task_handoff_review_20261115.md)）：**每個 `cost_table` 交付條件都綁定一個 pool，完整性由該 pool 在任務 targets 上的選項推導，不以回傳的表本身定義；選項整筆缺失與成本為 null 同樣算未知。`REQUEST_REFRESH` 的 `cost_table` 綁定唯一的背景 candidate，一般表或其他候選背景的表都不算完成。subject_refs 沒寫時，Runtime 在委派前唯一解析：input_refs 中唯一的 pool／candidate，若 input_refs 沒有 pool，則用目前的 active pool。解析結果寫入 TaskRequest 的 subject_refs 與 `runtime_bindings`；無法唯一解析（沒有 pool、多個 pool 或多個候選）時在委派前拒絕。

父 agent 選目標與交付條件；子 agent 在合法範圍內選方法。沒有指定 methods 時，Evaluation 保有估計方法選擇權。表中的可要求種類應以 action-specific 驗證固定下來，不能任意跨動作要求無關成果。

### 委派範例：Search 要求補成本

以下只展示 `REQUEST_ESTIMATE.arguments`；外層 targets、requested_budget、reason_codes 等沿用現有 ActionProposal。示意 ID 必須換成 observation 提供的真實引用。

```json
{
  "max_local_steps": 4,
  "task_request": {
    "objective": "為指定候選池補齊 BC 成本，供目前的局部搜尋使用。",
    "input_refs": [{"kind": "pool", "id": "pool:example"}],
    "expected_outputs": [{
      "key": "bc_costs",
      "kind": "cost_table",
      "min_count": 1,
      "subject_refs": [{"kind": "pool", "id": "pool:example"}],
      "reuse_policy": "TASK_OUTPUT",
      "coverage_policy": "REQUIRE_KNOWN",
      "methods": ["BC"]
    }],
    "version_policy": "PINNED"
  }
}
```

## 3. 回報：RETURN.arguments → TaskResult

`RETURN` 的 `arguments` 必須包含以下六個欄位，不接受其他欄位：

| 欄位 | 型別／要求 | 說明 |
|---|---|---|
| `completion_status` | `COMPLETED`／`PARTIAL`／`BLOCKED` | 子任務完成程度，與 Run 的 STOP 狀態分開 |
| `output_refs` | ArtifactRef 陣列，最多 64 筆 | 實際交付成果；可為空，不得放未提交結果 |
| `decision_summary` | 1–1000 字元字串 | 做了什麼、結果與限制；不填完整推理過程 |
| `unresolved_items` | 結構化陣列，最多 32 筆 | 未完成事項／限制，格式見下方 |
| `suggested_next_action` | 建議物件或 `null` | 給直接父任務的建議，不是待執行命令 |
| `schema_version` | 固定 `agentic-mpq-task/1` | 讓舊版空 RETURN 與新版契約可區分 |

未解項目固定為 `{code, severity, message, refs}`：code 是 1–64 字元大寫代碼，severity 為 `BLOCKING` 或 `LIMITATION`，message 為 1–1000 字元，refs 為最多 64 筆 ArtifactRef。例：`MISSING_COST`、`UNAVAILABLE_CAPABILITY`、`INSUFFICIENT_BUDGET`、`STALE_CONTEXT`、`NO_FEASIBLE_CANDIDATE`。Runtime 的實際失敗代碼應保留，不靠自由文字宣稱已排除阻礙。

建議物件固定為 `{action, reason, refs}`：action 是父角色合法的動作名稱，reason 為 1–1000 字元，refs 同上。它不帶工具 arguments、不提供 Grant、不觸發排程。Runtime 仍在父 agent 提交下一個 ActionProposal 時重新檢查能力、版本與預算。

| completion_status | 可接受條件 |
|---|---|
| `COMPLETED` | 所有 expected_outputs 通過，且沒有尚未解除的 BLOCKING 項目；可以附帶 LIMITATION |
| `PARTIAL` | 尚有條件未達成或仍有阻礙，但至少交付一項與需求相關、版本有效的完整或部分成果 |
| `BLOCKED` | 無法交付可用的需求成果；必須說明至少一項阻礙，可引用診斷／失敗證據 |

「已有一張表」不一定完成：若 REQUIRE_KNOWN 要求的 site 成本仍為 null，應是 PARTIAL。若父任務明訂 ALLOW_UNKNOWN，則可 COMPLETED，並以 LIMITATION 列出未知項目。沒有找到可行候選，若交辦的是產生候選，不能用 solver 執行成功替代任務完成。

### 正常 RETURN 範例

以下只展示 `RETURN.arguments`，不含 Runtime 自行注入的身份與用量。

```json
{
  "schema_version": "agentic-mpq-task/1",
  "completion_status": "COMPLETED",
  "output_refs": [{"kind": "cost_table", "id": "table:example"}],
  "decision_summary": "指定 pool 的 BC 成本已提交，涵蓋此次要求的搜尋範圍。",
  "unresolved_items": [],
  "suggested_next_action": {
    "action": "SOLVE_MILP",
    "reason": "父任務是 Search，可用這張表繼續搜尋。",
    "refs": [{"kind": "cost_table", "id": "table:example"}]
  }
}
```

### Runtime 產生的 TaskResult

TaskResult 保存已驗證的上述回報，並加入以下 Runtime 欄位：

| 欄位 | 來源與意義 |
|---|---|
| `task_id`、`parent_task_id`、`role`、`delegated_action` | 原 TaskRequest，禁止 agent 偽填 |
| `request_ref` | 原 TaskRequest 的 Artifact Store ref |
| `report_source` | `AGENT` 或 `RUNTIME`；後者為自動結束回報 |
| `termination_reason` | `AGENT_RETURN`、`LOCAL_STEP_LIMIT`、`LLM_BUDGET_EXHAUSTED`，或既有全域終止原因（例如 `MAX_STEPS`／`WALLTIME`／`BACKEND_FAILED`） |
| `completion_checks` | 每個 requirement key 的通過與否、匹配的成果引用、未通過原因；由程式計算 |
| `output_provenance` | 每個成果的生產 task／action、內容 ref、版本及是否重用輸入；從提交紀錄解析 |
| `versions_at_start`、`versions_at_end` | 模型／上下文變化，包含適用的 quantizer、range 與 routes |
| `resource_usage` | 從該 task 的 Grant 讀取實際 `used`，涵蓋子任務，包含工具與 LLM；不得採信 agent 自報 |
| `steps_used` | 該任務自己的提案步數；與包含子任務的資源用量分別記錄 |

TaskResult 作為不可變 Artifact 儲存，ref 放在狀態索引與 RETURN 執行結果；外層執行結果仍可保留 `status: RETURNED` 或 `TASK_ENDED` 以區分結束途徑。研究報告不可把父、子 `resource_usage` 再相加，否則會重複計費。

## 4. Runtime 驗證與提交順序

1. **先驗證形狀與身份**：只有目前 stack 頂端的局部任務可 RETURN；Coordinator 根任務不能 RETURN。字串／陣列限長、欄位完整、型別正確，JSON 數值必須有限。
2. **再解析引用**：所有引用必須已登錄且可讀；成功成果必須出自本任務／其子任務，或符合對應交付條件的 ALLOW_INPUT。共享狀態中別的任務的成果不能冒充本次新產物。Runtime 需補齊 pool／table／candidate 等產物的來源紀錄；未解項目的證據可引用可見的歷史輸入，但不能把它算作合格交付。
3. **檢查上下文**：model、calibration、pool／quantizer、range、搜尋 scope、背景 candidate、編譯 backend 與 MoE route context 等需相容。固定路由診斷不能滿足要求動態路由 validation 的條件；held-out test 不能滿足選模 validation。
4. **檢查需求與完成程度**：逐項驗證 expected_outputs。錯誤宣稱 COMPLETED 回 `TASK_INCOMPLETE`；引用錯誤回 `INVALID_TASK_OUTPUT`／`STALE_CONTEXT`；其他形狀錯誤沿用 `SCHEMA_INVALID`。不默默接受錯誤狀態。
5. **一致提交**：確認無未結算工具／LLM hold 及活動子任務後，產生 TaskResult、寫狀態索引與事件、關閉 Grant、移除目前 task；採既有持久化方式保證重啟後一致。父任務收到已提交的 report ref，再恢復排程。

驗證失敗時不關閉任務或釋放 Grant；被拒絕的 RETURN 仍按現有規則計一步，agent 可在剩餘預算內修正。相同 action_id／內容的重播須回原結果，不重複產生報告、扣預算或 pop 父任務。

`ALLOW_MODEL_TRANSFORM` 只放寬合法轉換所造成的模型／range 變化，不能放寬 calibration、資料用途或角色權限。回傳的新模型、pool、表必須彼此相容並記錄 lineage；舊模型產物只能列為歷史證據，不能混入新版本交付。沒有執行轉換也可完成只要求合法 pool 的任務。

## 5. 自動結束、父任務觀測與復原

`RETURN`、`_end_task()`、`hard_stop()` 共用一個 finalization 路徑。自動結束不呼叫 LLM 寫回報：Runtime 依已提交產物、原交付條件與失敗紀錄建立摘要／未解項目，並使用同一套完成檢查。

- 所有交付條件已通過：可記 COMPLETED，同時保留實際 termination_reason；不能只因產物數量非零就當完成。
- 條件未全通過而有可用的部分成果：PARTIAL。
- 沒有可用的需求成果：BLOCKED，附上步數／預算／工具等原因。
- Hard stop 由最內層子任務開始結算，使父報告能引用子報告；只持久化回報，不再啟動父 agent 或超出全域上限。Run 的停止原因不被任務完成狀態覆蓋。
- 尚未完成或僅開始執行的工具不能算成功成果。遇到 pending action 或未知用量，沿用既有復原／結算政策並明示不確定性，不為補報告重跑可能已有副作用的工具。

新增 `state.task_requests` 與 `state.task_results`，以 task_id 索引不可變 ref 與必要摘要，供存檔／續跑使用。artifact 提交時保存 task/action 來源；不能事後只用 `recent_results` 反推歸屬。

父任務 observation 增加：

- `task.request`：完整 TaskSpec 與 Runtime 的已授權範圍，取代原本只有自然語言字串的需求表示。
- `child_task_results`：最多 16 筆直接子任務摘要，最新結束者一定包含；摘要需帶狀態、終止原因、output refs、未解項目及建議。
- `child_task_result_index`：所有直接子任務的 task_id、狀態與 report ref；數量受全域任務／步數上限約束，不因最近三筆事件覆蓋而遺失。

完整 TaskResult 同時登錄於 evidence_index，以 `task_result:<task_id>` 命名，沿用 `READ_EVIDENCE` 的讀取、欄位篩選及大小限制，不增加新工具或另一條對話通道。父任務從下一輪 observation 取得回報；OpenRouter 的 RETURN tool response 仍配對至提出 RETURN 的原 `(role, task_id)`，不得塞進父角色尚未配對的 tool-call 歷史。

若回報產物之後因合法轉換過期，保留原報告，observation 另標記引用的目前可用性；不改寫歷史完成結論，也不讓父任務跳過後續工具的版本檢查。

## 6. Prompt 與 RulePolicy 需要一起更新

| 角色／位置 | 新增要求 |
|---|---|
| 共用 Prompt | 讀取結構化 TaskSpec；只引用已登錄產物；回報短摘要與證據，不回報完整思考過程；狀態不能由文字承諾代替檢查 |
| Coordinator | 委派時填 TaskSpec、輸入與交付條件；依 TaskResult 決定補測／重派／編譯／接受／停止；COMPLETED 不等於全域 ACCEPT |
| Quantization Policy | 回報模型／pool／量化器成果與限制；OS+ 後的交付綁定新模型及 range；測量子任務回來後自行判斷下一步 |
| Evaluation | 回報成本／量測引用、coverage、版本與 route context；未知項目不得藏成成功或 0 成本 |
| Search | 回報候選引用與尚缺成本／不可行原因；候選尚未 validation 必須說清楚；建議父任務 compile 不等於自動接受 |
| RulePolicy | 每個委派產生同一 TaskSpec；RETURN 依實際工具結果填相同報告，不能一律 COMPLETED；REQUEST_FULL_EVAL 明訂本次候選 |
| action_guide／schema | 委派與 RETURN 的欄位必須與 Runtime validator 相同，不再顯示空 arguments |

FOUR_AGENT 保留 Coordinator → Search → Evaluation 的巢狀交接；THREE_AGENT 的 Search 職責併回 Coordinator，但 Quantization／Evaluation 仍使用同一契約。SINGLE_AGENT 沒有局部 RETURN，不強迫建立假子任務；仍使用相同工具產物與證據檢查。新增回報所增加的 LLM token 成本照實計入，不另給某個變體額外預算。

## 7. Claude 實作順序與檔案位置

程式根目錄：[`agentic_mpq`](../../agentic_mpq/README.md)。以下工作尚未執行。

1. [`contracts.py`](../../agentic_mpq/src/agentic_mpq/contracts.py)：新增 TaskSpec、OutputRequirement、ArtifactRef、ReturnReport 的型別／驗證函式、版本與錯誤碼；維持單一 ActionProposal 入口。
2. [`runtime.py`](../../agentic_mpq/src/agentic_mpq/runtime.py)：先加來源索引與 completion checks，再擴充 `_delegate`／`observation`，最後讓 RETURN、`_end_task`、`hard_stop` 共用 finalization。同步更新 Prompt／action_guide 與 snapshot 初始化／載入。
3. [`backend.py`](../../agentic_mpq/src/agentic_mpq/backend.py)：同步公開 schema 與本地驗證；不假定 generic arguments schema 已能保證巢狀契約。維持 exactly-one-submit_action 與原 task 的 record_result 配對；不為這次改動擅自開啟尚未驗證的 strict 模式。
4. [`policies.py`](../../agentic_mpq/src/agentic_mpq/policies.py)：更新所有委派與正常／受阻 RETURN；使用相同觀測、成果與完成條件，不繞過 Runtime。
5. [`storage.py`](../../agentic_mpq/src/agentic_mpq/storage.py) 與 [`live.py`](../../agentic_mpq/src/agentic_mpq/live.py)：僅在現有 artifact／resume 機制需要時補接，確保任務報告與來源索引可續跑。
6. [`tests`](../../agentic_mpq/tests/)：新增契約與巢狀交接測試，更新既有 RETURN fixture，依下一節驗收；最後更新 runtime/schema/prompt 版本及實作狀態。

新版 run 強制新版契約。舊 run 仍可讀取；若要續跑，必須明確 migration：舊 task 需求標示 `LEGACY_UNSPECIFIED`，舊的 RETURNED 不能推論為 COMPLETED。不能由自然語言猜出交付條件；無法確定時保留歷史結果並拒絕直接按新版續跑。不得重寫歷史 artifacts、hash 或舊 run 結果。

## 8. 驗收條件

| 測試 | 必須證明 |
|---|---|
| 正常委派與 RETURN | TaskRequest 綁定正確輸入／父角色；父 observation 能取得經檢查的 TaskResult |
| 錯誤完成宣告 | 無成果或少於要求數量時，COMPLETED 被拒絕且 task／Grant 不被提前關閉 |
| 引用與來源 | 拒絕不存在、錯 kind、外部 task 冒領、過期版本引用；允許明確重用輸入及合法子任務成果 |
| 量化版本 | PINNED 不接受改版交付；授權 OS+ 可交付相容的新模型／pool，舊表不能混用 |
| MoE／validation | null 成本按 coverage_policy 判定；固定路由診斷不能冒充動態品質；錯 candidate／split／backend 不通過 |
| 局部與全域終止 | 步數／LLM 預算用完、全域 hard stop 都產生報告，不為寫摘要多呼叫 LLM；hard stop 不恢復父 agent |
| 巢狀任務 | Evaluation → Search → Coordinator 回給直接父任務；tool response 留在原 `(role, task_id)` |
| 預算與冪等 | 子用量只計一次、未用 Grant 正確釋回；相同 RETURN 重播、存檔續跑都不重複結算或 pop |
| 觀測持久性 | 超過三筆事件後仍可查完整子報告；新報告不被短摘要／索引丟失 |
| 非成功案例 | PARTIAL／BLOCKED 能保留可用成果與原因；建議下一步不被自動執行 |
| 變體與舊資料 | FOUR／THREE／SINGLE_AGENT 的 rule 閉環維持一致工具與預算語義；舊資料不被補寫成虛構完成報告 |

先以 fake backend／fake worker 做契約及錯誤路徑測試，再跑現有離線回歸。只有數值 adapter 行為被改動或回歸發現問題時，才需要重跑對應 tiny 真實模型檢查；這項交接契約本身不要求付費 live API 或重跑完整模型。

完成標準：所有結束路徑都有可追溯 TaskResult、Runtime 能拒絕沒有根據的完成宣告、父 agent 能穩定取回報告、三種變體回歸通過，並在 IMPLEMENTATION_STATUS 記錄實際驗證範圍。


## 後續：LLM 輸入大小控制（2026-11-16，待實作）

[context_budget.md](context_budget.md) 說明如何在這份契約之上建立精簡 observation、按需資料查詢、target scope 引用與有限歷史。原 TaskRequest／TaskResult 與成果仍完整保存；LLM 的資料視圖可以縮減，但交付條件、Runtime 解析的 subject_refs／runtime_bindings、版本與硬限制仍須保留。該文件屬新階段實作交接，不能以本契約已完成推論 context 管理也已完成。（2026-11-16 補記：context 管理已另行實作，見實作狀態；TaskRequest 仍保存完整 targets，只有送給 LLM 的視圖改用 scope 引用。）
