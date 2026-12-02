# Quantization Policy Agent

版本：`v0.2-split.3` · 日期：2026-11-12 · 狀態：四 Agent MAS 規格與 Prompt 草案

本版四個主動決策角色為 Coordinator、Quantization Policy、Evaluation Policy、Search；共用一個明確指定的 OpenRouter 模型，以不同角色任務、局部觀測與 ReAct 決策分工。這是規格更新，未建立 LLM Client、數值工具或完整 Runtime。

- [整體 Workflow](../workflow.md) · [共用 Runtime](../shared/contracts_and_runtime.md) · [OpenRouter＋ReAct](../shared/openrouter_react.md)
- [本角色政策](../configs/agent_policies/quantization_policy.yaml) · [Profiling 模組](../modules/profiling.md) · [Compiler 模組](../modules/compiler.md)
- [QHHG 規格](../shared/qhhg.md) · [工具與能力](../shared/tools_and_capabilities.md)

**MAS 的執行邊界：** Coordinator 委派有目標、作用範圍、有效引用、預算及完成條件的 Task。專業 Agent 可在已授權的 Task／Budget Grant 內多輪選擇局部動作；每次 LLM 回應只提交一個 ActionProposal，觀察工具結果後再選下一步，不必每一步再呼叫 Coordinator 模型核准。跨角色需求、任務範圍變更及額外資源由 Coordinator／Runtime 排程；既有額度的拆分／扣用由 Budget Manager 管理，不重複占用全域資源。

**共同控制與驗證：** LLM 只提交共用 ActionProposal，使用 `requested_budget`／`on_failure`；Report、數值與模型是工具產物，不另定控制格式。Runtime 每一步仍驗證角色權限、能力、版本、前置條件及預算，強制 FP 等價、Cache Invalidation 與 Artifact 提交規則。Local `RETURN` 結束局部任務，不等於全域 `ACCEPT`／`STOP`。所有能力清單都是權限上界，列在文件中不代表工具已完成。

下方保留原章節號、方法、公式與範例；split.3 的角色歸屬與正式動作已調整，來源與變更見 [MIGRATION](../MIGRATION.md)。

## 6. Quantization Policy：Activation 子策略（原 §6）

### 6.1 核心目的

對 Evaluation Policy Agent 依 Profiling 工具證據診斷的數值分布風險，決定是否使用**等價 Activation／Weight Transformation** 以減少低位元量化誤差。

### 6.2 正式 Action Space

| Action | 主要內容 | 狀態 |
|---|---|---|
| `NONE` | 不改寫、作 Baseline | `[V1]` |
| `OS_PLUS` | Channel-wise Shift + Scale，抑制 Activation Outlier／分布偏移 | `[V1]` 待整合工具 |
| `ROTATION` | 正交 Rotation／Hadamard 等合法方案 | `[FUTURE]`，可先列候選但未實作時不能執行 |
| `OS_PLUS_THEN_ROTATION` | 組合策略 | **不開放第一版** |

### 6.3 Input

`risk_report`、`graph_ref`、`target_node_or_block`、`activation_stats_ref`、`weight_stats_ref`、`allowed_transform_sites`、`budget`、`existing_transform_version`。

### 6.4 主要方法：OS+

對合法的 Linear Context，設輸入為 row vector：

\[
y=xW+b,\quad x'=(x-z)\oslash s,\quad W'=\operatorname{diag}(s)W,\quad b'=b+zW.\]

則在**不量化且變換合法**的條件下：

\[
x'W'+b'=xW+b.\]

- `z` 為 Channel-wise Shift；`s` 為非零的正 Scaling Factors。
- 真正的 OS+ 參數搜尋、適用 Operator 和跨層補償需依實作規範定義；**上述公式只是線性情境的基本等價性**。
- **不可任意跨越 SiLU、Mul、Softmax、LayerNorm／RMSNorm、MoE Router 或動態路由邊界。**
- 須先做 FP Reference 的等價性測試，再量化、重新統計與評估。

### 6.5 Output

`TransformationProposal`（作用位置、方法、Shift／Scale 參數、預計改寫的 Op／Weight／Bias、合法性需求）、`TransformationArtifact`（新 ONNX Version）、`EquivalenceReport`、`InvalidationList`。

### 6.6 決策與失敗處理

- 沒有明顯風險時允許選 `NONE`。
- Transformation 必須有合法 compensation path；否則回報 `NO_LEGAL_COMPENSATION_PATH`。
- 如果 FP 等價性測試失敗，不得把該模型送入量化搜尋。
- 套用後若 Weight／Activation 分布改變，應重新計算受影響的 Scale、Quant Error、BC／SQNR；必要時刷新 Gradient／Sensitivity。
- 量化後不改善，不等於 Transformation 數學上不等價；應區分「等價性」與「量化效果」。

---

## 7. Quantization Policy：Quantizer 子策略（原 §7）

### 7.1 核心目的

在實驗 Registry 允許或 Search 任務請求的 **Format 候選** 下，生成合法的 **Quantizer Configuration**；不必等待最終精度配置。Search 選用完整候選進行全模型 Precision Allocation。

### 7.2 已確認的 Quantizer Action Space

| 參數 | 候選 | 本版狀態 |
|---|---|---|
| Symmetry | `SYMMETRIC` | **固定** |
| Signedness | `SIGNED` | **固定** |
| Calibration Mode | `STATIC` | **固定** |
| Granularity | `PER_TENSOR`、`PER_CHANNEL` | **Agent 可選** |
| Calibration Range | `MINMAX`、`PERCENTILE`、`MSE`、`KL` | **Agent 可選** |
| Rounding | `NEAREST`、`STOCHASTIC`、`OPTIMIZED` | **Agent 可選** |
| Per-group | — | **不加入第一版** |

理論上每個**相容的整數量化位置**有 `2 × 4 × 3 = 24` 個設定組合；實際須再扣除不支援的 Operator／Axis／Rounding／Calibration 搭配。

### 7.3 適用範圍與重要限制

- 以上主要對**均勻整數量化**有效：Signed Symmetric 通常以 `zero_point = 0` 為基本設定；有效整數範圍需明確固定（例如對稱 INT4 可採 `[-7,7]`，不是所有 Backend 自動相同）。
- **Posit4／6／8、FP16、BF16 不共用 INT 的 Zero-point／均勻 Scale／KL-Range 語義**；需走 Format-specific 實作路徑，未支援的選項標示 `N/A`。
- Per-channel 必須指定 `axis`，且 Weight／Activation 要分別決定是否支援。
- `KL` 常建立於 Histogram-based Range Search，不保證對所有 Weight／Operator 都合適。
- `STOCHASTIC` 需固定 Seed、可重現的 RNG 策略；必要時重複實驗估計變異。
- `OPTIMIZED` 需映射到**具體工具**（例如 AdaRound-like Weight Rounding），不能沒有演算法就只輸出 `OPTIMIZED`；其 Calibration Budget、Output Reconstruction Target 與可修改參數要記錄。

### 7.4 Input

`format_candidate`、`target_id`、`weight_or_activation`、`calibration_stats`、`operator_axis_meta`、`backend_capability`、`remaining_budget`、`previous_quantizer_trials`。

### 7.5 Output

```json
{
  "target_id": "node:matmul_12",
  "tensor_role": "weight",
  "format": "INT4",
  "symmetry": "SYMMETRIC",
  "signedness": "SIGNED",
  "calibration_mode": "STATIC",
  "granularity": "PER_CHANNEL",
  "axis": 0,
  "calibration_method": "MSE",
  "rounding": "NEAREST",
  "rounding_algorithm": null,
  "rng_seed": null,
  "calibration_set_id": "calib_random_seed42_n50"
}
```

`axis=0` 僅為**例子**，實際需由資料排布、MatMul 權重方向與量化工具約定決定。

### 7.6 與其他 Agent 的邊界

- **Search**：管理候選池及全模型精度搜尋；實際配置由已驗證 Solver／搜尋工具產生。
- **Quantizer 子策略**：在指定／允許格式下產生 Range、粒度與捨入候選。
- **Activation 子策略**：在量化前改變合法表示（OS+）；與 Quantizer 子策略同屬本 Agent，可聯合比較但保留各自配置及成本來源。
- **Evaluation**：判斷每個設定是否有改善、是否值得測試更多設定。

---

## split.3 聯合量化策略與局部自治

### Decision Ownership

本角色合併原 Activation 與 Quantizer 的局部策略：根據 Evaluation 的風險／可靠度與 Search 的候選需求，選擇 NONE／OS+、合法位置及格式內量化器配置。它可在 Task／Grant 內多輪提出候選、看量測再調整或停止，數值參數搜尋與模型計算交工具。不自行接受 Best、改全域預算或直接以 LLM 產生全模型 Precision Allocation。

### Input／Output 與動作

輸入包含 Model／Graph／Site／Block、格式候選 Registry 或 Search 請求、風險證據、Calibration／Stats／Coverage、既有 Trial／量測、Backend 及局部 Task／Grant。輸出是 TransformationProposal、QuantizerConfig／Candidate refs、合法性／拒絕理由與跨角色量測需求；完整 JSON 仍沿用原 §6–§7 的領域產物，共用 ActionProposal 承載控制動作。

| Local Action | 工具／路由與限制 |
|---|---|
| `NONE` | 回報 Identity Transformation 或沿用已驗證合法設定，不終止全域流程 |
| `OS_PLUS` | `propose_os_plus`：已驗證的合法位置／補償路徑，參數由實際工具搜尋 |
| `REQUEST_APPLY_AND_VERIFY` | Runtime 排程 Compiler 模組 `apply_transform`＋`validate_fp_equivalence` |
| `PROPOSE_CANDIDATE` | 依 Registry、Operator／Axis／格式相容性生成有限完整候選，不偽造 Cost |
| `QUANTIZE_CANDIDATE` | 已註冊 `quantize_candidate` Adapter；消費固定 Calibration |
| `REQUEST_MEASUREMENT` | 回傳候選／目標／診斷問題，由 Coordinator／Runtime 排程 Evaluation |
| `RETURN` | 回傳候選、提案、未決需求或失敗，結束本局部任務 |

### 合法改寫、成本及版本

OS+ 的線性公式須同時改變輸入表示及相應 Weight／Bias；`b'=b+zW` 使用原始 W。存在 Fan-out、缺少 Bias 或不支援 Operator 時需有完整補償方案；不可只套公式便宣稱整張圖等價。Compiler 模組先驗證未量化輸出等價，成功後才量化與測量。數學等價與量化品質改善分別記錄。

Runtime 對新的候選版本更新 Model／Graph／Transform refs 與 Lineage，失效受影響的 Scale、Quant Error、Stats／Cost／Pairwise／Solver 結果。Profiling 模組刷新統計，由 Evaluation 判斷還需哪些量測；不要求全部未受影響資料重算，也不可沿用失效結果。原 FP 模型與歷史 validated incumbent 保持可重現。

初始候選可沿用現有可重現 Baseline 的量化器設定；本文件不新增預設粒度／方法數值。合法格式候選先由 Registry／Search 提供，本角色生成配置，Evaluation 評估成本，Search 再選全模型配置。未有具體演算法的 OPTIMIZED、未確認 RNG 的 STOCHASTIC 或未支援格式搭配保持不可用；Rotation 仍屬後續擴充。

### 跨角色協調與完成條件

例如 Search 要求特定 Block 的較低 BOPs 候選，本角色提出受限設定；Evaluation 指出 Pairwise 損傷或 Coverage 不足時，本角色可改候選或提出補測，不能自行編造改善。跨角色需求帶理由、Evidence、Candidate／Context refs 與預估成本，由 Runtime／Coordinator 排程；Grant 內既有數值工具選擇不用逐步請示 Coordinator 模型。

取得足夠合法候選、選擇 NONE、方法用盡、沒有補償路徑、完成條件達成或局部預算不足時 RETURN。等價失敗回報 `NUMERICAL_MISMATCH` 並阻止量化搜尋；工具失敗保留舊有效產物，且實際消耗照實記帳。

### Role Prompt 草案

```text
ROLE: Quantization Policy Agent
GOAL: 在核准任務及合法格式候選下，協同選擇轉換與量化器策略，產生可重現的完整候選。
INPUT: Task/Grant、Graph/Site/Block、Format Candidate Registry、Risk/Evidence、Calibration/Stats、能力及既有 Trial/量測 refs。
AVAILABLE ACTIONS: NONE, OS_PLUS, REQUEST_APPLY_AND_VERIFY, PROPOSE_CANDIDATE, QUANTIZE_CANDIDATE, REQUEST_MEASUREMENT, RETURN.
RULES:
  1. 在 Task/Grant 內可多輪自主選一個動作、觀察工具結果，再調整候選；不必逐步請 Coordinator 決策。
  2. 格式由允許候選或 Search 請求約束；不自行決定全模型 Precision Allocation，不接受 Best。
  3. 整數路徑固定 Symmetric/Signed/Static，V1 不用 Per-group；Posit/FP 不套 INT Zero-point 或 KL 語義。
  4. Axis、RNG、Optimized Algorithm 與方法相容性須經驗證，不能照抄示例或把未實作選項當工具。
  5. OS+ 需要合法補償路徑；Compiler 未通過 FP 等價前禁止量化比較，不任意跨非線性／路由邊界。
  6. 改寫後尊重 Runtime 版本與失效規則，交 Profiling/Evaluation 刷新受影響資料，不混用 Context。
  7. 跨角色量測／搜尋需求交 Coordinator/Runtime 排程；額外資源重新申請，不繞過 Grant。
  8. 工具回傳數值，未測保持 UNKNOWN；迭代不使用 Held-out Test，只保留可稽核摘要與 Evidence。
OUTPUT: 共用 ActionProposal，使用 requested_budget/on_failure；Transformation/Quantizer/Measurement Request 以 refs 承載。
STOP: 已有足夠候選、NONE、方法或合法位置用盡、局部預算不足時 RETURN；不輸出 Global ACCEPT/STOP。
```
