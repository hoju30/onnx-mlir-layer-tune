# Context 輸入大小控制審查（2026-11-16）

結論：主要功能已接入，離線測試通過，BOUNDED 路徑已有縮小 request 的證據；但仍有 **4 項可重現問題**，目前不宜標示完整驗收完成。此次僅審查、執行離線驗證及新增報告，未修改實作，也未呼叫 live API。

## 已確認的結果

- 在 onnx-mlir venv 實際執行 `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src ../../venv/bin/python -m unittest discover -s tests`：**239 項全部通過，17.779 秒**。此次沒有再跑 HTQ venv 的完整測試。
- `context.py`、READ_CONTEXT、scope 引用、COMPACT observation、HistoryManager、大小量測、CLI 設定均已接入。既有測試涵蓋分頁、scope、綁定回歸、工具配對、重試及 BOUNDED 超限拒送。
- 唯讀核對 `runs/lm_rule_tiny_context_20261116` 與 `runs/moe_rule_tiny_context_20261116`：均為真實數值工具加 RulePolicy，21 步、0 次拒絕、5 個 TaskResult 均 COMPLETED，沒有 LLM 呼叫。pool、cost table、allocation 內容雜湊與各自 `*_rule_tiny_handoff_20261115` 的 FULL run 相同。validation NLL 分別為 **6.224395629816746**、**6.203385298177014**。這是核對已有紀錄，沒有重新執行模型。
- 核對 `runs/context_bench_20261116/context_benchmark.json`：合成 dense／MoE fixture 各模式均 29 次假 transport 呼叫；COMPACT＋BOUNDED 的最大 request 分別 **94,385／94,925 字元**，低於 96,000；FULL 分別 425,193／5,830,736 字元。結果及數值產物相同。此 benchmark 的 READ_CONTEXT 次數均為 0，不能代表大量查詢的成本，也不是實際 token 或 API 費用量測。

## 1. P1：COMPACT＋APPEND_ONLY 未執行 request 硬上限

位置：[context.py:866](../../agentic_mpq/src/agentic_mpq/context.py#L866)、[backend.py:405](../../agentic_mpq/src/agentic_mpq/backend.py#L405)。

`HistoryManager.prepare()` 在非 BOUNDED 分支直接回傳完整歷史及量測結果，沒有比對 `max_request_characters`。Backend 隨後直接進入 `before_attempt()` 與 transport。FULL 沒有限制是既定對照行為；**COMPACT＋APPEND_ONLY 仍有有效的字元上限設定，不能跳過驗證**。

重現：使用 `tests/test_backend.Harness` 假 transport，設定 COMPACT、APPEND_ONLY、request 上限 8,000、observation 上限 4,000、tool result 上限 2,000；逐輪加入約 600 字元的 observation，正常配對每次工具回覆。

- 第 5 次 request 已達 **8,025** 字元，仍送出。
- 15 次全部送出，最大 **21,944** 字元，沒有 context 錯誤。
- 相同 fixture 使用 BOUNDED，15 次最大 **7,842** 字元。

影響：文件建議的 APPEND_ONLY 相容性替代模式可能越過使用者設定的輸入上限。每輪 observation 符合限制，仍無法阻止歷史累積。

建議：是否整理歷史與是否檢查總上限分開。APPEND_ONLY 保持歷史不變，但在最終 messages＋tools 超限時，於預留費用前回 `CONTEXT_BUDGET_EXCEEDED`，交由 Runtime 受控結案。

驗收：加入 COMPACT＋APPEND_ONLY 的連續多輪測試；確認超限輪沒有 authorization／transport／費用，並分別驗證根任務與子任務結案。FULL 對照行為維持原樣。

## 2. P1：resume 還原歷史，卻重用 action ID

位置：[backend.py:241](../../agentic_mpq/src/agentic_mpq/backend.py#L241)、[backend.py:273](../../agentic_mpq/src/agentic_mpq/backend.py#L273)、[backend.py:513](../../agentic_mpq/src/agentic_mpq/backend.py#L513)。

新 Backend 的 `_proposals` 固定從 0 開始；讀取 `llm_histories.json` 時沒有還原或重建提案序號。相同 task 再次從 `llm:<task>:0001` 產生 ID，與 Runtime 已提交的冪等紀錄衝突。這是目前 resume 的整合缺口；新增的歷史還原測試沒有把恢復後的 proposal 送進 `Runtime.execute()`。

實際重現使用正常的 Runtime／ArtifactStore 與假 transport：

1. coordinator 執行 `READ_CONTEXT(evidence_index)`，成功提交 `llm:coordinator:0001`，記錄工具結果及歷史。
2. 用 `Runtime.resume()` 及新 Backend 讀回同一個臨時 run。
3. 提出 `READ_CONTEXT(cost_tables)`；歷史成功讀回，但 action ID 又是 `llm:coordinator:0001`。
4. Runtime 回 **`REJECTED / ACTION_ID_CONFLICT`**。

不同提案被拒會浪費 LLM 呼叫及步數；若內容完全相同，則可能被當成舊提案 replay，得到舊結果。不能僅以「turns 成功還原」驗證續跑。

建議：持久化／重建 proposal 序號，或以 Runtime 管理的持久識別機制為新提案分配不衝突 ID。真正的 replay 仍使用原 ID；也需涵蓋 Runtime 已提交、歷史尚未落盤的中斷邊界。

驗收：完成一次真實 `execute → record_result → resume → propose → execute` 的離線整合測試，確認新 ID 唯一、新查詢取得目前結果、真正 replay 不重複扣步數。

## 3. P2：READ_EVIDENCE 顯示成功，查詢內容卻被再次省略

位置：[runtime.py:1376](../../agentic_mpq/src/agentic_mpq/runtime.py#L1376)、[runtime.py:575](../../agentic_mpq/src/agentic_mpq/runtime.py#L575)。

`_read_evidence()` 只檢查 `content` 的大小，再加入 status、來源、版本等封裝。完整結果可能超過工具回覆上限；`tool_reply()` 隨後把 content 換成 `omitted_characters`，卻保留 SUCCESS。

重現：註冊合法的合成 DIAGNOSE_RISK evidence，其中一個 site 含 989 個浮點數；使用 `READ_EVIDENCE` 指定該 site 與該欄位，上限 12,000 字元。

| 項目 | 實際結果 |
|---|---|
| 查詢的 content | 11,909 字元，通過 `_read_evidence` 檢查 |
| 加入來源等封裝後 | 12,214 字元 |
| 送入 Backend 的 tool reply | 618 字元，仍為 SUCCESS |
| LLM 實際收到的 content | `{"omitted_characters":11909}`，沒有查詢數值 |

影響：違反規格 §6.3「查詢資料不得再次縮成引用」。Agent 可能反覆查詢，卻一直拿不到要求的內容。這不是數值資料被修改；完整資料仍在 Artifact Store，但這次成功回覆沒有交付資料。

建議：READ_EVIDENCE 應以**完整序列化回覆**檢查上限，超限明確拒絕並提示縮小範圍或使用 READ_CONTEXT 分頁。一般工具結果投影不能再次省略成功查詢的資料。

驗收：加入 content 低於上限、加上封裝後剛好超限的測試；確認結果為可理解的讀取錯誤，或提供仍包含實際資料的合法分頁，不能 SUCCESS 加省略占位符。

## 4. P2：長歷史整理會丟失仍有用的失敗原因

位置：[context.py:827](../../agentic_mpq/src/agentic_mpq/context.py#L827)、[context.py:882](../../agentic_mpq/src/agentic_mpq/context.py#L882)、[context.py:729](../../agentic_mpq/src/agentic_mpq/context.py#L729)。

工作紀錄僅保留最近 24 筆移出回合；更舊內容變成 action＋status 的計數。大小壓力下還可降為 8 或 0 筆。沒有獨立保留未解問題、失敗的具體方法／對象與原因。最新 observation 只補回最近 3 筆 task error，亦沒有讀取完整失敗事件／舊工作紀錄的 READ_CONTEXT resource。

實際重現：SINGLE_AGENT 臨時 Runtime、COMPACT＋BOUNDED、`max_completed_turns=1`。先建立 pool，再執行 4 次產生不同錯誤的 USE_BC，之後進行 28 次合法 READ_CONTEXT；沒有修復這些失敗。

- 第 33 輪組裝的 request 為 **21,320 字元**，沒有接近 96,000 上限。
- 第一個錯誤 `UNRESOLVED_RANGE_1` 已從整份 request 消失；最新 observation 只保留錯誤 2、3、4。
- 原始 audit event 仍保有錯誤 1，但 agent 沒有對應的查詢入口。它只能看到較早 USE_BC 曾失敗的彙總次數。

影響：字元控制達成，卻未達規格 §6.1 的決策記憶要求；長流程可能重試已失敗的配置或遺漏待處理依賴。此測試證明資訊遺失，沒有據此宣稱已量測到品質下降。

建議：將「尚未解決的失敗／依賴」與一般歷史分開保存，記錄動作、參數或對象、版本、錯誤、來源引用與處理狀態；保留必要摘要，其餘提供有範圍限制的分頁讀取入口。不能只剩 action/status 次數且無法查回。

驗收：多於 24 個被移除回合、至少 4 種未解失敗；確認後續 request 或明確查詢介面仍能取得每個未解問題的原因與對象，resume 後亦相同。

## 尚未驗證／尚未完成的範圍

- **BOUNDED live probe 尚未執行**。目前的假 transport 配對測試不能證明實際 provider 接受整理後的 reasoning history。模式對應的 probe gate 已接入，應保留。
- **角色資料視圖尚未完成**：四個角色仍使用共同的摘要／索引架構；工具授權與提示有區別，但規格 §3.2 要求的角色資料選取尚未落實。實作紀錄已揭露這點，因此 C0–C4「完成」應理解為主流程接入，不能視為全部驗收條件完成。
- benchmark 沒有實際 LLM 規劃與付費用量；後續應補有分頁查詢、長歷史、resume 的案例，再評估整個 run 的 token、費用、延遲及品質。

建議先補修問題 1–3，再完成問題 4 的記憶／查詢策略，通過離線整合驗收後才進行 BOUNDED live probe。
