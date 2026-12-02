# Context 補修複驗（2026-11-16）

結論：前次 [context_budget_review_20261116.md](context_budget_review_20261116.md) 的 **4 項問題已通過此次複驗**。在本次檢查範圍內，未發現新的阻擋問題；仍不能把離線驗收當成實際 provider 相容性或 token／費用效果的驗證。

此次只做審查、離線測試與文件記錄，沒有修改實作或呼叫 live API。

## 實際執行的驗證

在 `experiments/agentic_mpq` 執行：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src ../../venv/bin/python -m unittest discover -s tests
```

結果：**251 項測試全數通過，19.422 秒**。此次沒有重跑 HTQ venv 的完整測試。

| 前次問題 | 本次核對與重驗 | 結果 |
|---|---|---|
| COMPACT＋APPEND_ONLY 越過 request 上限 | 重新執行上限 8,000、每輪約 600 字元 observation 的原始案例：送出前 4 輪，最大 6,634；第 5 輪回 CONTEXT_BUDGET_EXCEEDED，未新增授權、transport 或用量紀錄。BOUNDED 對照 15 輪最大 7,995，皆符合上限。完整套件也驗證根／子任務受控結案 | 通過 |
| resume 重用 action ID | `Runtime.attach()` 將已提交 ID 傳給 Backend，接續序號；新增測試將恢復後提案實際交給 Runtime 執行。另驗證跨角色委派、待執行工具及已提交 RETURN 的中斷邊界，見下文 | 通過 |
| READ_EVIDENCE 成功但查詢內容被省略 | 重跑單一 site、989 個浮點數的案例：完整封裝超過 12,000 時回 EVIDENCE_TOO_LARGE；改讀較小欄位，SUCCESS 原樣交付 `mean: 0.5`。成功的 READ_CONTEXT／READ_EVIDENCE 不再走一般結果縮減路徑 | 通過 |
| 長歷史遺失未解失敗原因 | 新增 task_failures，獨立於有限歷史。完整套件驗證 4 個未解失敗、1 個後來成功的失敗，以及其後 28 次查詢；原因、對象、解決狀態與 resume 均保留。另以 12 組失敗驗證超過摘要頁面的可查性 | 通過 |

## 額外檢查的邊界

**跨角色中斷恢復**使用臨時 Runtime、真實 ArtifactStore 與 scripted provider，數值工具為合成 fixture：

1. coordinator 委派已提交，但尚未記錄工具回覆時中斷；恢復後補回 DELEGATED，維持 1 步及原有的子任務，不重複委派。
2. quantizer 的 PROPOSE_CANDIDATE 已存入 pending history、尚未執行時中斷；恢復後只執行一次。
3. quantizer 的 RETURN 已提交、尚未記錄工具回覆時中斷；恢復後把 RETURNED 補給原 quantizer task，父任務狀態保持正確。
4. coordinator 繼續至 STOP。最終 4 步、pool 工具只執行 1 次，新 action ID 的序號接續至 0004。

**超過摘要頁面的失敗資料**使用 SINGLE_AGENT 合成 fixture：產生 12 組不同失敗，設定每頁摘要 2 筆。從 observation 的 cursor 接續，以每次 3 筆查詢，4 次額外分頁取回其餘 10 筆；共 12 筆、無遺失或重複。最早的錯誤與原始 proposal 可讀回，resume 前後 catalog 相同。

## 已有執行紀錄的核對

以下為唯讀核對 Claude 已產生的結果，並非此次重新執行模型：

- `runs/lm_rule_tiny_contextfix_20261116`、`runs/moe_rule_tiny_contextfix_20261116` 都是 21 步、0 次拒絕、5 個 TaskResult 均 COMPLETED，沒有 LLM 呼叫。
- validation NLL 分別為 **6.224395629816746／6.203385298177014**；incumbent、pool、cost table、allocation 與補修前的 COMPACT run 相同。
- `runs/context_bench_contextfix_20261116` 的 dense／MoE COMPACT 最大 request 為 **93,956／88,518 字元**，均低於 96,000；FULL／COMPACT 的結果與產物一致，工具配對及 reasoning 原樣保留檢查沒有失敗。
- benchmark 仍為合成資料與假 transport，READ_CONTEXT 次數為 0；不能當成大量按需查詢情境或實際 API 成本的結果。

## 仍待完成的範圍

- 規格 §3.2 的角色專屬資料視圖：目前仍使用共同摘要／索引，工具授權與提示有區別。
- BOUNDED live probe：尚未驗證實際 provider 對整理後 reasoning history 的接受情形。
- 實際 LLM 的 token、費用、延遲與決策品質；包括查詢較多、長歷史及 resume 的情境。
- task_failures 記錄被拒動作；子任務的 unresolved_items 仍透過 child_task_results／READ_CONTEXT task_results 取得，尚未合併為同一份清單。

因此，前次四項補修可標示離線驗收通過；完整研究實驗仍需後續的 live 相容性與效果驗證。
