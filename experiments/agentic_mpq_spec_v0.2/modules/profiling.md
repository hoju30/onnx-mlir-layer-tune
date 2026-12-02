# Profiling／Graph Builder／Calibration 工具模組

版本：`v0.2-split.3` · 日期：2026-11-12 · 狀態：確定性工具模組規格，非 LLM Agent

本模組承接原始 §5 的數值／圖／校準方法與 I/O；四 Agent MAS 中不再配置獨立角色 Prompt、OpenRouter 呼叫或局部決策者。它按已授權請求執行具體工具並回傳真實報告。原章節號保留作來源追蹤，角色歸屬變更見 [MIGRATION](../MIGRATION.md)；此文件不表示方法已完成實作。

- [整體 Workflow](../workflow.md) · [模組設定](../configs/modules/profiling.yaml)
- [Evaluation Policy Agent](../agents/evaluation.md) · [Quantization Policy Agent](../agents/quantization_policy.md) · [Search Agent](../agents/search.md)
- [共用 Runtime](../shared/contracts_and_runtime.md) · [工具與能力](../shared/tools_and_capabilities.md) · [QHHG](../shared/qhhg.md)

Runtime 對請求執行 Schema、角色授權、能力、版本、前置條件與 Grant 檢查；模組不能自行核准預算、放寬限制、接受 Best 或啟動另一個 LLM。成功／部分支援／不支援／錯誤均以型別化 ToolResult 與 Artifact refs 回報，耗用由實際執行器計數。

## 5. Profiling 工具模組（原 §5）

### 5.1 核心目的

提供 **Architecture-aware Quantization Profiling** 的 Graph 解析、數值統計、Calibration 管理與規則化風險證據。診斷假說、追加資料及量測策略由 Evaluation Policy Agent 決定；本模組不決定 Precision 或下一個研究任務。

### 5.2 Input

| 輸入 | 說明 |
|---|---|
| FP ONNX／ONNX-MLIR Graph | Operator、Tensor、Weight、Shape、連線 |
| `dataset_registry` | 可用校準資料、Metadata、抽樣限制 |
| `calibration_budget` | 最大樣本／Token／Forward 數 |
| `previous_profile` | 之前統計、Coverage、版本 |
| `cost_summary`（選擇性） | BC／SQNR 等摘要、排序異常位置 |
| `capability_registry` | 已支援的 Graph Pattern 與 Sampling 方法 |

### 5.3 方法 A：Quantization-aware Hierarchical Heterogeneous Graph（QHHG）

**基本節點**：`Op`、`Tensor`、`Initializer/Weight`、`Pattern/Block`、`Expert`（如適用）。

**基本關係**：`PRODUCES`、`CONSUMES`（含 input index）、`BELONGS_TO`、`DATA_DEPENDS_ON`；額外區分 `CANDIDATE_INTERACTION` 和 `MEASURED_INTERACTION`。

**節點特徵**：Operator Type、Tensor Shape／DType、Channel Axis、Layer Position、Graph Fan-in／Fan-out、Parameter Count、估計 FLOPs、結構角色。

**數值特徵**：Min／Max／Percentile、Mean／Variance、Per-channel／Per-token 統計、Outlier Ratio、量化前後 Error Stats、Calibration Coverage。

**圖版本管理**：ONNX Graph Rewrite 後更新 Graph Version，保存原 Node ID 到新 Node ID 的映射；不可僅用不穩定的順序 index 辨識 Node。

**優先辨識的 Pattern**：

1. CNN：Conv、Depthwise Conv、Residual Add／Skip Branch。
2. Transformer：Q／K／V、Softmax、Residual、RMSNorm／LayerNorm、SwiGLU Gate／Up／Down。
3. MoE：Router、Top-k、Experts、Expert-weighted Combine；需區分 Dynamic Routing 和 Fixed Routing。

**原則**：結構只產生風險標籤，不能直接把 `Gate` 或 `Router` 的 BC 分數任意乘上固定常數。**完整 QHHG Schema、Graph Extraction、Pattern Matching、Annotation、Interaction Candidate Generation 及測試詳見 §24。**

### 5.4 方法 B：Calibration Data Preparation

V1 採實驗設定的 `FIXED_RANDOM` + 固定 Seed。`STRATIFIED`／`COVERAGE_AWARE` 仍屬後續方法，只有具體工具已實作、驗證且實驗明確允許時才可選；Coverage 不足本身不代表自動切換取樣演算法。Profiling 模組依已授權請求做以下工作：

- 取得校準樣本 Manifest、Seed、Sample／Token ID、資料來源與預處理版本。
- 統計分布穩定性、各 Channel／各層覆蓋、Sequence Length；MoE 額外記錄各 Expert Token 數和 Route Frequency。
- 對不足的 Coverage 回傳證據與缺漏；Evaluation Policy Agent 決定是否提出 `REQUEST_MORE_CALIBRATION`，Coordinator 提出額度分配，Runtime Budget Manager 核准後才可追加。
- **校準資料、代理決策用 Validation、最終 Test 必須切分**，避免大量多輪選參數後再拿同份資料當無偏的最終性能證據。
- 已選出的固定 Calibration Set 在同一個比較實驗中要可重現；追加時應版本化，而非無聲替換。

### 5.5 方法 C：風險證據（診斷策略歸 Evaluation）

建議標籤：

`CHANNEL_IMBALANCE`、`ACTIVATION_OUTLIER`、`DISTRIBUTION_SHIFT`、`CALIBRATION_UNSTABLE`、`LOW_EXPERT_COVERAGE`、`WEIGHT_ACTIVATION_COUPLING`、`CROSS_LAYER_DEPENDENCY`、`BRANCH_MERGE`、`NONLINEAR_BRANCH`、`ATTENTION_COUPLING`、`ROUTING_DEPENDENCY`、`TRANSFORM_QUANT_COUPLING`。

模組回傳的規則證據可來自具明確定義的統計閾值、圖結構及已觀測失配；Evaluation Policy Agent 負責整合診斷假說與建議。**Evidence 和 Hypothesis 必須分離**。

### 5.6 Output

```json
{
  "profile_id": "profile_12",
  "graph_ref": "graph://v3",
  "calibration_set_id": "calib_random_seed42_n50",
  "risk_items": [
    {
      "target_id": "block:swiglu_12",
      "risk_codes": ["NONLINEAR_BRANCH", "ACTIVATION_OUTLIER"],
      "observations": ["Gate/Up meet at Mul", "Down input has high channel imbalance"],
      "recommended_actions": ["ESTIMATE_PAIR", "TRY_OS_PLUS"],
      "evidence_refs": ["graph://v3/block12", "stats://v3/down12"]
    }
  ],
  "coverage_report_ref": "coverage://v2",
  "statistics_ref": "stats://v3"
}
```

**實作驗收**：可穩定辨識指定 Pattern；Graph Node ID 可回連 ONNX Node／Tensor；不同 Seed 的 Calibration 覆蓋差異可量測；不會把結構風險宣稱為已實測 Interaction。

---

## split.3 模組責任、呼叫契約與驗收

### 工具與策略分工

Graph Builder／Pattern Matcher／Streaming Stats／Calibration Manager 均是本模組的確定性工具：

| 子工具 | 工作與產物 |
|---|---|
| Graph Builder | 由真實 ONNX／高階 MLIR 解析 Op／Tensor／Initializer 與有方向的資料依賴，保存 Scope、Operand Index、Source Mapping |
| Pattern Matcher | 用已驗證規則辨識 Residual／SwiGLU 等結構，回報 VERIFIED／PARTIAL／UNSUPPORTED 及 Evidence |
| Statistics／Coverage Collector | 依固定資料執行，收集 Weight／Activation、Channel／Token／Expert 統計，保存定義、Axis、版本及用量 |
| Calibration Manager | 在已核准資料額度內抽樣／追加，記錄固定 Seed、Sample／Token ID、Split、預處理及 Manifest 版本 |
| Annotation／候選證據工具 | 將統計附至穩定 Site／Tensor refs，建立有上限的未量測 Interaction 候選 |

Evaluation Policy Agent 決定查哪些圖資訊、補哪些統計、哪些風險需要量測及是否申請更多 Calibration；Coordinator 管任務與資源，Budget Manager 核准並結算。模組只實作已授權的資料蒐集／規則，不獨立選擇實驗方向。原 §5.6 JSON 的 `recommended_actions` 為風險報告的示意建議資料，不是工具執行命令或權限證據；split.3 的實際診斷／量測選擇屬 Evaluation。

### 建圖、改圖與回饋的界線

1. 原始 FP 模型是不可變參考；Graph Builder 讀取模型建 QHHG，不自行改網路。
2. 新 Calibration 或量測通常更新 Stats／Coverage／Interaction Annotation，不改純結構圖；不同統計版本不得無聲混用。
3. OS+／QDQ 等模型改寫由 Compiler 模組執行；Runtime 提交新版本及 Lineage，再要求 Graph Builder 更新受影響圖／Mapping。原始 Semantic Graph 與量化執行圖可獨立保存。
4. Runtime 依變更失效受影響候選成本與 Context；本模組僅刷新明確範圍的圖／統計。未受影響且版本有效者可重用，歷史 validated incumbent 的 Artifact 保留。
5. 結構候選邊不等於真實資料流或數值交互損傷；未量測時不填 `interaction_value`。

### 輸入、輸出與失敗

工具輸入使用目前 Model／Graph refs、目標 Site／Block、Calibration Manifest／Dataset Registry、Stats 定義與合法 Grant refs。較大的 Tensor／IR 保存在 Artifact Store，只把受限摘要與索引回傳 Agent。

`build_qhhg`／`validate_qhhg`／`match_patterns`、原 `build_quant_graph`／`detect_architecture_patterns` 的對應，依共用工具 Registry 的實際 Adapter 決定；不得把提案函式名當成多套已完成工具。蒐集使用 `collect_profile`／`attach_calibration_stats`，資料準備使用 `prepare_calibration`。詳細 Schema、建圖骨架及驗收沿用[QHHG 規格](../shared/qhhg.md)。

Shape 不明、未知 CustomOp、Coverage 不足、版本過期或資料不相容時回傳 PARTIAL／UNSUPPORTED／型別化錯誤，不猜 Tensor、Gate 身分或低敏感度。模組不回傳 Agent 的 `RETURN` Action，也沒有 Role Prompt。工具結果經 Runtime 驗證／提交後，由原 Task 的 Agent 繼續局部迭代。
