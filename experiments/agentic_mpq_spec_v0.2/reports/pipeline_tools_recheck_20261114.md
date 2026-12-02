# Pipeline 工具完成度與四項修正複查

日期：2026-11-14。範圍：目前 `agentic_mpq` 的 ResNet18 真實工具、角色交接與離線測試。這次未修改程式、呼叫 API 或重跑昂貴模型；本文件是複查結果。

## 結論

前次報告的四項問題，主呼叫路徑均已修正並通過回歸驗證。ResNet18 的候選生成、成本建表、搜尋、native 編譯、validation 與最終 test 已有實作及既存實測產物。

仍不能將整個研究 pipeline 標為「全部完成」：本次重現了同模型更換 quantizer 後四 Agent 規則式 policy 漏搜尋的問題，以及 evidence 的版本標註與舊 run 恢復缺口。真實 LLM 操作真工具的端到端驗證、部分原規格能力亦尚未完成。

## 一、前次四項問題的複查

| 原問題 | 結果 | 本次驗證 |
|---|---|---|
| 校準 subset 選錯 | 已修 | estimator 統一使用 `_estimator_inputs()`。以實際 `.npy` 小型資料呼叫 OUTPUT_KL／RECON_MSE 路徑，確認 wide128 取得 wide 的128筆資料；HAWQ 入口亦確認，於 Hessian 計算前停止 |
| 診斷證據無法跨角色讀取 | 主路徑已修 | `evidence_index` 提供來源及摘要，Quantization Policy 可用 `READ_EVIDENCE` 篩選 site／欄位並讀取 Evaluation 產物；仍有下述版本標註缺口 |
| OS+ 後 RulePolicy 反覆選舊表 | 已修 | Observation 隔離歷史模型資料，policy 依 active quantizer 選表，轉換後重校準 range；FakeWorker＋真 SciPy 求解可跑到 STOPPED，候選屬新模型，沒有 stale／quantizer mismatch 拒絕 |
| OS+ 接受 Posit objective | 已修 | p4e1／p6e1／p8e1 均於 precheck 拒絕，未呼叫 worker、匯出圖或收工具成本；INT 目標仍可通過 |

相關測試：[test_review_20261114.py](../../agentic_mpq/tests/test_review_20261114.py)。

全部離線測試：`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src ../onnx-mlir-layer-tune/venv/bin/python -m unittest discover -s tests -v`，**130 項全部通過**。先前172項包含測試繼承造成的重複執行，現在共用設定已拆出，因此不能用數量減少解讀為刪除功能。

## 二、本次仍發現的整合問題

### [P1] 同模型更換 quantizer 後，FOUR_AGENT 規則式 policy 漏搜尋

- **重現條件：** m0 的 quantizer A 已有成本表與候選；再用 `PROPOSE_CANDIDATE` 將 activation 改成 SYMMETRIC，建立同為 m0 的 quantizer B，讓 RulePolicy 繼續。
- **實際結果：** B 的 BC 表會建立，但 FOUR_AGENT 因已有 A 的候選而跳過 `RUN_SEARCH`，最後只編譯／評估舊候選並停止。相同小型情境下，FOUR_AGENT 的 B 候選／新搜尋次數是0／0；THREE_AGENT 是1／1。
- **影響：** 新 range、symmetry 或 rounding 所形成的新量化器可能沒有真正被搜尋，並把控制流程差異混入四對三的研究比較。
- **建議：** 搜尋排程應檢查 active quantizer 的成本表是否已被求解，而非只看所有候選是否非空。舊量化器候選可保留作品質比較。
- **位置：** [policies.py](../../agentic_mpq/src/agentic_mpq/policies.py) `_coordinate()`，135–140行；[runtime.py](../../agentic_mpq/src/agentic_mpq/runtime.py) `observation()` 的候選按模型版本篩選。

### [P2] Evidence 缺少模型／校準／量化器版本

- **重現條件：** m0 上取得診斷，切換到 OS+ 的 m1 後再次查看 `evidence_index`／`READ_EVIDENCE`。
- **實際結果：** 舊診斷仍可讀，但來源沒有 model／graph／calibration／quantizer 版本，也沒有 current／stale 標示，角色無法可靠判斷數值適用背景。
- **建議：** 登錄 evidence 時保存版本與 Context，Observation／讀取結果顯示有效性；歷史證據仍可保留，但不可當成目前模型的統計。
- **位置：** [runtime.py](../../agentic_mpq/src/agentic_mpq/runtime.py) evidence commit（663–672行）、`_read_evidence()`（704–730行）。

### [P2，相容性] 舊 run 恢復後沒有 evidence 索引

舊 state 若已有 `evidence` 但沒有 `evidence_index`，`resume()` 只補一個空索引，沒有遷移既有證據。小型重現為 evidence=1、index=0，`READ_EVIDENCE` 不在合法動作中。新建立的 run 不受此項影響；恢復舊 run 時應補索引或明確要求遷移。位置：[runtime.py](../../agentic_mpq/src/agentic_mpq/runtime.py) `resume()`，290–293行。

## 三、Pipeline 工具完成度

狀態說明：「已接入」表示有實作與可調用接點；「已有數值證據」依已保存的工具／規則式執行產物，不代表本次重跑了完整模型，也不代表已證明 Agent 有研究收益。

| 階段 | 目前能力 | 完成度與邊界 |
|---|---|---|
| Context／資料 | ResNet18 的模型、site、固定 calibration／validation／test 與 provenance | 已接入、有實測；現有新版 context 為21個site、pool64＋wide1024、validation1000、test2572。沒有動態新增樣本／策略化選圖 |
| 圖與診斷 | QHHG、基礎 Residual／SwiGLU 辨識、權重與 activation 統計 | 基礎能力已接入；複雜結構與其他模型尚未完整驗證，evidence 版本仍需補強 |
| Weight quantizer | INT4–8、Posit4／6／8、per-channel／per-tensor、Nearest／Stochastic／AdaRound | 已接入、有數值證據；Posit 尚無 Stochastic／AdaRound |
| Activation quantizer | INT4／6／8、Posit8、Affine／Symmetric、固定／MinMax／Percentile／MSE／KL range | 已接入、有數值證據；activation 量化仍為 per-tensor，per-channel 統計或 OS+ 不等同 per-channel quantizer |
| OS+ | Conv 輸入 shift／scale 搜尋、補償改寫、FP 等價檢查、新模型版本 | ResNet18 範圍已接入、有數值證據；objective 目前限INT，仍需完整驗證跨版本的自適應決策效果 |
| 成本估計 | BC／B＋C、SQNR、Output KL、Recon MSE、HAWQ-style | 已接入、有數值證據；Posit activation 只能走 BC/native，不能走ORT模擬類 estimator |
| 選擇性評估 | Pairwise SQNR、Conditional SQNR、Residual Block、activation profile | 已接入、有數值證據；`REFRESH_SENSITIVITY` 實際更新條件SQNR，尚非在量化背景下重新backward／更新BC梯度敏感度 |
| 搜尋 | HiGHS、交互項MILP、LP repair、Pareto beam、局部範圍、多樣候選 | 已接入、有小型最優解與ResNet18成本表驗證；需先修上述同模型quantizer切換的排程問題 |
| 編譯 | ONNX-MLIR、有限輸出檢查、rounding一致性 | 已接入、有實際shared library；產物仍為FP32＋QDQ，非packed低位元模型或實機低位元加速證據 |
| 品質評估 | 固定validation top1／top5／loss、結束後一次held-out test | 已接入、有真實圖片推論產物 |
| Agent／Runtime | 四／三／單Agent、Grant、LLM與工具時間帳務、trace／resume／回滾 | 已實作並有離線測試；evidence版本與舊run遷移有上述缺口 |
| Live LLM＋真實工具 | `cnn-run --policy live` 入口及有限費用設定 | 接線存在；目前保存的REAL報告都是RULE_POLICY，尚無完整live run驗證證據 |

HAWQ 目前仍會在 wide＋GPU worker 可用時預設註冊；`--disable-tool USE_HAWQ` 可排除。這次未變更研究方法選項。

## 四、建議順序

1. 先修同模型 quantizer 切換的搜尋排程，補上 FOUR／THREE／SINGLE 的同情境回歸。
2. 補 evidence 的版本／Context與有效性，若要恢復舊run再補索引遷移。
3. 在固定模型、資料、候選工具與有限費用下，驗證真實LLM操作真工具的完整迴圈。
4. 若研究要涵蓋真正BC sensitivity refresh、動態校準、activation per-channel或LLM／MoE，再逐項擴充；這些不能視為目前已完成。

既有證據：[rule smoke](../../agentic_mpq/runs/cnn_rule_smoke_20261113/evaluation_report.json)、[held-out test](../../agentic_mpq/runs/cnn_rule_smoke_20261113/test_report.json)、[AdaRound run](../../agentic_mpq/runs/cnn_rule_adaround_20261113/evaluation_report.json)、[工具數值驗證](../../agentic_mpq/runs/qp_tool_checks_20261113/README.md)。
