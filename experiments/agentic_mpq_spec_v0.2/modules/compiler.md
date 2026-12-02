# Compiler／Rewrite／Build 工具模組

版本：`v0.2-split.3` · 日期：2026-11-12 · 狀態：確定性工具模組規格，非 LLM Agent

本模組承接原始 §10 的數值／圖／編譯方法與 I/O；四 Agent MAS 中不再配置獨立角色 Prompt、OpenRouter 呼叫或局部決策者。它按已授權請求執行具體工具並回傳真實報告。原章節號保留作來源追蹤，角色歸屬變更見 [MIGRATION](../MIGRATION.md)；此文件不表示方法已完成實作。

- [整體 Workflow](../workflow.md) · [模組設定](../configs/modules/compiler.yaml)
- [Evaluation Policy Agent](../agents/evaluation.md) · [Quantization Policy Agent](../agents/quantization_policy.md) · [Search Agent](../agents/search.md)
- [共用 Runtime](../shared/contracts_and_runtime.md) · [工具與能力](../shared/tools_and_capabilities.md) · [QHHG](../shared/qhhg.md)

Runtime 對請求執行 Schema、角色授權、能力、版本、前置條件與 Grant 檢查；模組不能自行核准預算、放寬限制、接受 Best 或啟動另一個 LLM。成功／部分支援／不支援／錯誤均以型別化 ToolResult 與 Artifact refs 回報，耗用由實際執行器計數。

## 10. Compiler 工具模組（原 §10）

### 10.1 核心目的

按已核准的 Transformation／Quantizer／Allocation Plan，透過固定白名單 Adapter 產出可執行、可檢查的 ONNX／ONNX-MLIR、QDQ／Fake Quantization 與 Compile／Run Artifacts。路徑選擇依受控 Registry／規則，不另啟動 Compiler LLM。

### 10.2 Input

`model_version`、`graph_ref`、`transformation_plan`、`quantizer_configs`、`allocation_plan`、`supported_pass_registry`、`compile_target`、`validation_tolerance`。

### 10.3 主要方法與工具

| 方法 | 職責 | 狀態 |
|---|---|---|
| Graph Rewrite | OS+ 或合法等價變換 | `[V1]` 待整合、需完整驗證 |
| QDQ Insertion | 指定 Node 或 Tensor 的 Quantize／Dequantize | `[CURRENT]` 既有基礎 |
| Format Mapping | 將 Search Config 映射至現有 INT／Posit／混合格式 Pass | `[CURRENT]` 既有基礎 |
| Pass Selection | 使用已確認支援的 ONNX-MLIR Pass | `[V1]` Tool 層封裝 |
| Graph／Type／Shape Verifier | 驗證 IR 合法性及支援限制 | `[V1]` |
| FP Equivalence Check | 驗證 OS+／Rotation 等轉換的未量化輸出等價性 | `[V1]` |
| Build／Runtime Report | 編譯成功、錯誤、執行時間、產物位置 | `[V1]` |
| Real Low-bit Kernel | INT4／Posit 專用高效率 Kernel | `[FUTURE]` |

### 10.4 Output

- `compiled_artifact_ref` 或 `qdq_model_ref`
- `model_version`／`graph_version`
- `compile_report`：pass chain、版本、status、錯誤與 log
- `equivalence_report`：FP output max／mean error、比較條件
- `quantization_report`：量化器設定、Node 覆蓋、實際使用的 Format 路徑
- `invalidation_report`：哪些統計、Cost、Solver Results 需要刷新

### 10.5 Compiler 模組的責任界線

本模組不得：

- 根據 LLM 主觀估計 ΔNLL。
- 自己決定改變 Hard Budget 或最終選哪個 Node 使用 INT4。
- 在沒有 Kernel 的情況宣稱 End-to-end Low-bit Latency 改善。
- 執行超出已註冊工具與測試邊界的任意新 Pass。

---

## split.3 確定性改寫與驗證路徑

### 呼叫者與固定工具功能

Quantization Policy 提交合法 Transformation／Quantizer 候選；Search 產生完整 Allocation Plan；Evaluation 需要相容、已通過驗證的模型產物。跨角色需求由 Coordinator／Runtime 排程，本模組使用核准請求與 Grant 執行固定工具流程。

| 工具功能 | 既有提案 API／路徑 | 必要條件 |
|---|---|---|
| 合法圖改寫 | `apply_transform` | 明確 Proposal、受支援 Operator／補償路徑、原 Model／Graph 版本 |
| 未量化等價檢查 | `validate_fp_equivalence` | 原 FP／新變換模型、固定比較資料與已解析容差 |
| 指定候選量化／QDQ | `quantize_candidate` 或明確映射的 Compiler Adapter | Format／Axis／Tensor Role／Quantizer 演算法與能力相容 |
| Build／Verify | `compile_and_verify` | 完整 Allocation／Quantizer／Transform refs、合法 Target／Pass Registry |
| Report／失效回報 | Compiler ToolResult 及 InvalidationReport | 實際 Status／Error、模型與工具版本、Mapping／Lineage |

不得自由生成 Compiler Pass／Shell，不根據主觀品質判斷自行改 Precision 或量化器設定。Pass Chain 由已註冊路徑與驗證規則映射；不支援的組合回報原 Owner，不額外呼叫一個隱藏的「修復 Agent」。

### OS+ 與量化執行的順序

先依已驗證合法條件在獨立候選分支改寫，再對未量化 FP 輸出作等價檢查；失敗即阻止進入量化。基本線性情境需同時處理輸入 Shift／Scale 及 Weight／Bias 補償，詳細公式沿用[Quantization Policy 原 §6.4](../agents/quantization_policy.md)。多消費者、缺 Bias 或跨非線性邊界需具體合法方案，不能用線性示例直接推論整圖。

成功後 Runtime 依固定規則提交新 Model／Graph／Transform 版本、Source Mapping 與受影響依賴；再由 Profiling 模組更新圖／統計，Evaluation 重新評估相關候選。Compiler 不自行建立風險診斷或決定量測量；數學等價與量化品質是兩種不同報告。

最終 Allocation 的 QDQ／Format Mapping／Build 及 Graph／Type／Shape／Runtime Verify，依已註冊路徑進行。若已有同版本、相同配置且有效的 Build Artifact，可在 Runtime 檢查後重用，不假設每次量測都必須重複改寫／編譯。

### 版本、錯誤與驗收

- 保存原始 FP 模型、各候選版本及 validated incumbent；候選失敗不能覆寫原模型或歷史最佳結果。
- ToolResult 包含實際編譯狀態、Pass Chain、版本、Target、容差、Source Mapping／Lineage、Log 及 Invalidation refs；耗用照實結算。
- 無合法補償路徑回報 `NO_LEGAL_COMPENSATION_PATH`，FP 等價失敗回報 `NUMERICAL_MISMATCH`，Build 失敗回報 `COMPILATION_FAILED`；保留可稽核錯誤。
- Graph Builder 與 Compiler 職責分開：前者解析／更新分析 QHHG，後者改寫／建置候選執行模型，二者不互相假冒。
- Compiler／FP Verify 成功不等於 Accuracy／PPL 改善；Evaluation Engine 仍須固定 Validation，Runtime 才可更新 Best。
- QDQ／Fake Quant 路徑不代表有實機 INT4／Posit Kernel 或端到端加速。能力未驗證時回報不支援，不補造通過結果。

本模組沒有 Agent Role Prompt 或 Global／Local Action Enum。它回傳 ToolResult，由原 Agent Task 繼續 ReAct 或由 Runtime 完成固定子流程；不另消耗一個 Compiler LLM 的推論成本。
