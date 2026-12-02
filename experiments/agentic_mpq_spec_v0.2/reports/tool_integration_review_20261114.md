# Agentic MPQ 工具整合問題簡要報告

日期：2026-11-14。用途：交由 Claude 修正前次審查發現的四項問題。

ResNet18 的真實量化、成本估計、搜尋、編譯與評估工具已接入。本報告聚焦工具之間的接線問題；以下問題曾以小型 mock／FakeWorker 重現，目前尚未修正。P1 建議在正式 live 實驗前優先處理，P2 為特定參數下的功能錯誤。

## 1. [P1] 部分 estimator 誤用校準子集

- **問題／影響：** `USE_OUTPUT_KL`、`USE_RECON_MSE`、`USE_HAWQ` 接受 `calibration_subset="wide"`，worker 卻讀預設的 `pool`。外層成本表仍標示為 `wide`，導致資料來源錯標。
- **重現：** pool 為 64 張時，指定 wide 64 張會讀到 pool；指定 wide 128／256 張會因超出 pool 大小而失敗。BC、SQNR 的 subset 傳遞正確，不受此問題影響。
- **修正與驗收：** 將指定的 subset 傳入實際校準資料讀取函式；以可區分內容的 pool／wide 資料驗證讀取索引、樣本數與成本表 metadata 一致。
- **位置：** [mpq_worker.py](../../agentic_mpq/src/agentic_mpq/mpq_worker.py) 的 `_simulator()`（534 行）、`op_hawq()`（1323 行）；[cnn_tools.py](../../agentic_mpq/src/agentic_mpq/cnn_tools.py) 的 `calibration_of()`、`estimator()`。

## 2. [P1] 診斷證據無法跨 Agent 讀取

- **問題／影響：** Evaluation 能在自己的工具回應中看見診斷數值，但其他角色收到的 Observation 只有雜湊引用，近期結果也省略診斷內容。目前沒有可查詢 artifact 內容的工具，Quantization Policy 因此無法直接根據這些統計選擇 OS+。
- **重現：** Evaluation 執行 `DIAGNOSE_RISK` 後 `RETURN`，再啟動 Quantization Policy 任務；新角色看不到先前的 outlier／activation 統計內容。
- **修正與驗收：** 提供受限且可追溯的 evidence 摘要，或新增受控 artifact 查詢工具。確認 Coordinator 與 Quantization Policy 能讀到診斷重點及來源，而非只有引用字串。
- **位置：** [runtime.py](../../agentic_mpq/src/agentic_mpq/runtime.py) 的 `_brief()`（416 行起）、`observation()`、`RETURN` 處理。

## 3. [P1] OS+ 後規則式 policy 反覆選取舊成本表

- **問題／影響：** 模型切換後只清空 `active_pool`；舊成本表與候選仍出現在 Observation，沒有明確區分目前有效與歷史資料。RulePolicy 因看見舊表而跳過新表建立，搜尋反覆得到 `QUANTIZER_MISMATCH`，消耗步數卻無法推進。
- **重現：** 原模型建立 pool＋BC 表 → 執行 OS+ → 建立新模型 pool → 讓 RulePolicy 繼續；它仍挑選舊表。
- **修正與驗收：** 依目前模型版本與 active pool 的 quantizer 篩選可用表及候選，保留歷史資料供追溯。驗證 OS+ 後能重新估計、搜尋、編譯及評估，舊表不會被當成新模型的成本。
- **位置：** [runtime.py](../../agentic_mpq/src/agentic_mpq/runtime.py) 的 model commit（624 行起）、`observation()`；[policies.py](../../agentic_mpq/src/agentic_mpq/policies.py) 的 `_coordinate()`、`_search()`。

## 4. [P2] OS+ 接受 Posit 目標，但計算只支援 INT

- **問題／影響：** OS+ 的參數檢查允許 `p4e1/p6e1/p8e1`，worker 卻使用只有 INT 格式的 `BITS` 查表，執行時會失敗，且前面可能已花費 graph export 的成本。
- **重現：** `OS_PLUS(weight_format="p6e1")` 通過 precheck，進入目標函數後得到 `KeyError('p6e1')`。
- **修正與驗收：** 第一版可先將 OS+ objective 限制為已實作的 INT 格式；或另行實作 Posit objective。未支援參數必須在扣款及執行工具前拒絕。
- **位置：** [cnn_tools.py](../../agentic_mpq/src/agentic_mpq/cnn_tools.py) 的 `os_plus_check()`（465 行起）；[mpq_worker.py](../../agentic_mpq/src/agentic_mpq/mpq_worker.py) 的 `op_os_plus_search()`（1055 行）。

## 驗證範圍與研究設定

前次審查的 172 項離線測試全部通過，但未涵蓋上述問題；修正時應補上對應回歸測試。本次僅整理報告、核對程式位置，未修改程式，也未呼叫 API 或重跑真實模型。

`USE_HAWQ` 是否保留為 Agent 可選工具，屬另外的研究範圍決策。若主線先沿用 BC，建議停用該動作、保留 HAWQ 作獨立 baseline；即使停用，第 1 項中的 OUTPUT_KL／RECON_MSE 仍需修正。
