# 結構化任務交接實作檢查

日期：2026-11-15。檢查對象：Claude 實作的 `agentic-mpq-task/1`；state schema 0.2、Prompt 0.10。此次檢查未修改程式、既有測試或模型產物。

## 結論

TaskRequest、結構化 RETURN、Runtime 完成檢查、來源索引、自動結束回報與父任務觀測已接上。架構仍為 Shared State 加父子任務委派；尚未加入 Pub–Sub 或 Group Chat。

現有 199 項離線回歸通過；另以 synthetic fixture 重現兩個與 `subject_refs` 綁定有關的完成判定缺口。因此可確認主流程已接通，但不能宣稱所有交付條件都已完整驗證。

## 已核對的功能

- [taskflow.py](../../agentic_mpq/src/agentic_mpq/taskflow.py)：TaskSpec、成果引用、OutputRequirement、RETURN 報告的共用驗證；提供 COMPLETED／PARTIAL／BLOCKED。
- [runtime.py](../../agentic_mpq/src/agentic_mpq/runtime.py)：保存不可變 TaskRequest／TaskResult，記錄成果的 task／action 來源；正常 RETURN、局部上限與 hard stop 共用 `_finalize`。父任務可讀取 `child_task_results`，完整報告可用 READ_EVIDENCE 取得。
- [backend.py](../../agentic_mpq/src/agentic_mpq/backend.py)：委派／RETURN 使用同一套本地形狀驗證，工具結果仍配對原角色與任務。
- [policies.py](../../agentic_mpq/src/agentic_mpq/policies.py)：RulePolicy 產生 TaskSpec，依 Runtime 的 completion preview 回報；完整評估指名候選。
- 與寫規格前保存的來源雜湊比對，數值 adapter／worker 沒有變更；主要程式改動為 runtime、backend、policies、demo，新增 taskflow。

## 本次驗證

在 `experiments/agentic_mpq` 執行：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src ../../venv/bin/python -m unittest discover -s tests
```

結果：199 項，8.778 秒，全部通過。本次沒有再跑另一個 venv；IMPLEMENTATION_STATUS 記錄的兩環境測試是 Claude 的交付紀錄。

另讀取 Claude 已保存的 tiny 模型 run，核驗各自五份 TaskRequest／TaskResult 的內容雜湊與 completion checks；沒有重新執行模型：

| Run | 結束狀態 | 步數 | 子任務 | 拒絕事件 | Validation NLL |
|---|---|---:|---|---:|---:|
| `lm_rule_tiny_handoff_20261115` | STOPPED | 21 | 5 個 COMPLETED | 0 | 6.224395629816746 |
| `moe_rule_tiny_handoff_20261115` | STOPPED | 21 | 5 個 COMPLETED | 0 | 6.203385298177014 |

兩者 NLL 均與同目錄的 `*_rule_tiny_review_20261114` 相同。這些是 rule-policy 的真實 tiny 工具流程，沒有 live LLM 呼叫；可驗證工程整合，不能據此宣稱多 agent 決策品質或通訊效率提升。

## 待補強 1：REQUIRE_KNOWN 可漏查候選選項

位置：[Runtime._artifact_fails](../../agentic_mpq/src/agentic_mpq/runtime.py)、[TaskSpec 驗證](../../agentic_mpq/src/agentic_mpq/taskflow.py)。

重現方式：

1. 使用既有 demo fixture 建立兩個 site、每個 site 有 `low`／`high` 的 pool。
2. 建立 REQUEST_ESTIMATE，input_refs 含此 pool，coverage_policy 為 REQUIRE_KNOWN，但 subject_refs 留空。現有 schema 接受此請求。
3. 讓暫存的 fixture estimator 回傳涵蓋兩個 site、但第二個 site 缺少 `high` 成本的表。表的 ID 依內容重新計算；現有 validate_table 接受它。
4. RETURN 宣稱 COMPLETED：Runtime 接受並結束任務。
5. 對照組只把 pool 加進 subject_refs，其餘相同：RETURN 被拒，錯誤為 TASK_INCOMPLETE，指出一個 site 缺已知成本。

原因：未指定 pool subject 時，完成檢查以成本表「已存在的選項」當應檢查全集，因此消失的選項不會被視為缺值。

影響：父任務可能收到錯誤的完成狀態。後續 solver 仍有 MISSING_COST 檢查，但交接時的 REQUIRE_KNOWN 承諾已失效。

建議：成本要求必須明確綁定 pool，或由 Runtime 在委派前唯一解析並寫入契約；完成檢查應由指定 pool 與任務 targets 推導所需選項，不能以回傳表本身定義完整性。新增「選項整筆缺失」與「成本為 null」兩種反例。

## 待補強 2：REQUEST_REFRESH 可未綁定背景候選就完成

位置：[validate_task_spec](../../agentic_mpq/src/agentic_mpq/taskflow.py)、[Runtime._artifact_fails](../../agentic_mpq/src/agentic_mpq/runtime.py)。

重現方式：

1. 使用既有 demo fixture 建立 pool 與已登錄 candidate。
2. 建立 REQUEST_REFRESH，input_refs 含 candidate 與 pool，但 cost_table requirement 的 subject_refs 留空。現有 schema 只確認 input_refs 中有 candidate，因此接受。
3. Evaluation 執行 fixture USE_BC，取得沒有 background_candidate_id 的成本表。
4. RETURN 宣稱 COMPLETED：Runtime 接受。
5. 對照組把 candidate 加進 subject_refs：同一張表被拒，錯誤為 TASK_INCOMPLETE，原因為未以要求的背景候選作條件。

原因：背景候選的存在檢查在 input_refs，實際成本表的綁定檢查卻只讀 subject_refs，兩者沒有強制連結。

影響：一項「對指定候選刷新成本」的任務，可能只產生一般成本表就被標為完成。

建議：REQUEST_REFRESH 的成本交付條件必須綁定指定背景 candidate；若缺失或有多個候選而無法唯一確定，在委派前拒絕。產物必須符合所要求的刷新上下文。新增一般成本表、其他候選背景表與正確背景表的對照測試。

以上兩項使用暫存 synthetic runtime 重現，沒有改動專案中的 estimator，也沒有觀察到已保存的 tiny run 觸發這些問題。

## 文件與驗證邊界

- [IMPLEMENTATION_STATUS](../IMPLEMENTATION_STATUS.md) 已追加實作完成紀錄，但 [規格首頁](../README.md)、[task_handoff.md](../shared/task_handoff.md) 與共用契約補充段落仍寫「待實作／尚未實作」。應同步標示現況，保留舊敘述作為有日期的歷史紀錄。
- 尚未驗證 live Claude 在新版較長 Prompt 下的任務規劃、回報合規率與 token 成本。
- 本次沒有變更通訊拓樸或平行排程；Shared State 的 observation 體積與效率需另做量測。
