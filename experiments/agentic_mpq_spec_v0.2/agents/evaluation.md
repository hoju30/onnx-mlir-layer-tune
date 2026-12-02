# Evaluation Policy Agent

版本：`v0.2-split.3` · 日期：2026-11-12 · 狀態：四 Agent MAS 規格與 Prompt 草案

本版四個主動決策角色為 Coordinator、Quantization Policy、Evaluation Policy、Search；共用一個明確指定的 OpenRouter 模型，以不同角色任務、局部觀測與 ReAct 決策分工。這是規格更新，未建立 LLM Client、數值工具或完整 Runtime。

- [整體 Workflow](../workflow.md) · [共用 Runtime](../shared/contracts_and_runtime.md) · [OpenRouter＋ReAct](../shared/openrouter_react.md)
- [本角色政策](../configs/agent_policies/evaluation.yaml) · [Profiling 模組](../modules/profiling.md) · [Compiler 模組](../modules/compiler.md)
- [QHHG 規格](../shared/qhhg.md) · [工具與能力](../shared/tools_and_capabilities.md)

**MAS 的執行邊界：** Coordinator 委派有目標、作用範圍、有效引用、預算及完成條件的 Task。專業 Agent 可在已授權的 Task／Budget Grant 內多輪選擇局部動作；每次 LLM 回應只提交一個 ActionProposal，觀察工具結果後再選下一步，不必每一步再呼叫 Coordinator 模型核准。跨角色需求、任務範圍變更及額外資源由 Coordinator／Runtime 排程；既有額度的拆分／扣用由 Budget Manager 管理，不重複占用全域資源。

**共同控制與驗證：** LLM 只提交共用 ActionProposal，使用 `requested_budget`／`on_failure`；Report、數值與模型是工具產物，不另定控制格式。Runtime 每一步仍驗證角色權限、能力、版本、前置條件及預算，強制 FP 等價、Cache Invalidation 與 Artifact 提交規則。Local `RETURN` 結束局部任務，不等於全域 `ACCEPT`／`STOP`。所有能力清單都是權限上界，列在文件中不代表工具已完成。

下方保留原章節號、方法、公式與範例；split.3 的角色歸屬與正式動作已調整，來源與變更見 [MIGRATION](../MIGRATION.md)。

## 8. Agent 規格 ⑤ Evaluation & Estimation Agent

### 8.1 核心目的

整合原 Profiling 的診斷政策與 Cost Estimation 策略：**根據圖／統計與預測失配診斷風險，選擇測哪些候選、採用何種估計／量測、是否刷新統計及追加 Calibration，維護估計可靠度。** Graph、Stats 與真正數值由 Deterministic Tools 執行。

### 8.2 Input

`profile_ref`、`candidate_configs`、`cached_statistics`、`baseline_outputs`、`current_model_version`、`comparison_context`、`available_metrics`、`budget`、`previous_predicted_vs_measured_results`。

### 8.3 Level 1 — Single-node Estimators

| Estimator | 主要目標 | 典型需求 | 優先級 |
|---|---|---|---|
| `BC` | Bias／Variance + Sensitivity 損傷估計 | 既有 Forward／Backward 統計 | `[CURRENT]` 核心 |
| `SQNR` | 量化訊號與雜訊品質 | Forward／QDQ 統計 | `[CURRENT]` 核心 |
| `RECON_MSE` | 局部 FP vs Quant Output | Forward | `[V1]` 建議 |
| `GRADIENT_ALIGNED` | 保留 Gradient 與誤差位置配對 | Forward + Backward | `[FUTURE]` 或先驗證 |
| `OUTPUT_KL` | FP／Quant 模型輸出分布差異 | Forward 到 Logits | `[FUTURE]` |
| `FISHER_APPROX` | 梯度平方／誤差加權 | Backward 統計 | 研究對照 |
| `HESSIAN_APPROX` | 二階曲率或 HVP 近似 | Backward／HVP | 高成本擴充 |

**注意：** BC／SQNR／MSE／KL 是不同尺度；不能直接加總。比較評分方法時，先用固定評估集上的 Spearman／Kendall、Top-k Recall 或 Cost–Quality Pareto 性能證明預測品質，若要合併分數，需使用有訓練／驗證依據的校正映射。

### 8.4 Level 2 — Interaction-aware Estimation

**Interaction 是非加性效應**。定義在相同 Baseline／Context：

\[
D_A=L(Q_A)-L(FP),\quad D_B=L(Q_B)-L(FP),\quad
D_{AB}=L(Q_{AB})-L(FP)
\]

\[
I_{AB}=D_{AB}-D_A-D_B.
\]

- `I > 0`：聯合損傷比單點相加更大；`I < 0`：部分抵銷；`I ≈ 0`：在該背景下近似可加。
- **在已有上游量化的 Context** 下，應改以同一個 Context Baseline 定義條件式增量，不得混用 FP-only 的單點數據。
- 交互項依賴 Node、Format／Quantizer Settings、Transformation、Calibration Set、模型版本與背景配置。
- 二元交互不代表能捕捉三元以上高階 Interaction。

#### 8.4.1 Interaction Type（發生什麼事）

| Type | 典型結構／風險 | 首選評估 |
|---|---|---|
| `W_A_COUPLING` | 同一 Conv／MatMul 的 Weight + Activation 同時量化 | W-only／A-only／W+A Pairwise |
| `CROSS_LAYER` | 前層配置影響後層輸入與量化損傷 | Conditional／Progressive Refresh |
| `BRANCH_MERGE` | Residual Add、平行分支匯合 | Error Correlation／Block Evaluation |
| `NONLINEAR_BRANCH` | SwiGLU Gate × Up、非線性連接 | Gate／Up Pairwise／Block |
| `ATTENTION_COUPLING` | Q×K、Softmax、Attention×V | Q／K Pairwise、Score／Output KL 或 MSE |
| `ROUTING_DEPENDENCY` | MoE Router／Expert、路由切換 | Fix-route vs Dynamic-route、Top-k Agreement |
| `TRANSFORM_QUANT_COUPLING` | OS+／Rotation 與 INT／Posit 格式交互 | Transformation×Format 聯合測試 |

#### 8.4.2 Estimation Method（怎麼測）

| 方法 | 說明 | 注意事項 |
|---|---|---|
| `SELECTIVE_PAIRWISE` | 選指定 Node/Format Pair 做聯合量化 | 成本高；不可暴力列舉全部 |
| `BLOCK_EVAL` | 比較整個 Residual／SwiGLU Block 的 FP vs Quant Output | 測到 Block Error 不等於已分解 Pairwise Contribution |
| `CONDITIONAL_EVAL` | 固定上游已量化配置，再量測目標 Node | 需保存 Context ID |
| `ERROR_CORRELATION` | 以輸出誤差內積／共變異近似 Branch 耦合 | 對 MSE 可解釋，不等於真實 ΔNLL |
| `CROSS_HESSIAN` | 以二階交叉曲率估計聯合損傷 | 定義擾動位置；高成本，局部近似可能失效 |
| `CLADO_STYLE` | Forward-based Cross-layer Approximation | 需自行實作並確認與原研究設置差異 |
| `SHAPLEY_APPROX` | 抽樣不同背景配置的邊際效應 | 和 Pairwise Interaction 不同，成本較高 |
| `PROGRESSIVE_REFRESH` | 更新既有配置下的 Sensitivity／Error Statistics | **更新策略，不是 Interaction Type** |
| `FULL_EVAL` | 完整配置 QDQ Inference | 最準的直接品質觀察之一，但成本高且受資料集代表性影響 |

### 8.5 Level 3 — Full Evaluation

- CNN：Top-1／Task Loss，適用時比較 Logit MSE／KL。
- LLM／MoE：Token-level NLL、PPL、Logit KL；MoE 額外 Route Agreement、Top-k Margin、Per-expert Coverage。
- 測試候選時使用固定、版本化的 Validation Set；最終報告另用未參與策略選擇的 Test Set。
- 預測與實測的差異可表示為排序錯誤、校正後的殘差等；**不能把 BC 原始數值直接減去 ΔNLL 當同單位誤差**。

### 8.6 Output

```json
{
  "candidate_key": "sha256:...",
  "estimation": {
    "method": "BC",
    "score": 0.529,
    "score_unit": "bc_proxy",
    "calibration_ref": "calib://...",
    "context_id": "fp_reference"
  },
  "measurements": {
    "delta_nll": 0.504,
    "ppl": null,
    "validation_set_id": "val_fixed_v1"
  },
  "reliability": {
    "ranking_mismatch_detected": true,
    "confidence_source": "paired_candidate_validation",
    "sample_coverage_ok": true
  },
  "recommended_next_actions": ["ESTIMATE_BLOCK", "REFRESH_SENSITIVITY"],
  "cost_record_ref": "cost://experiment_009"
}
```

**範例值來自既有討論的示意脈絡，不表示每次執行都會測得此結果。**

---

## split.3 診斷與量測策略

### Decision Ownership

Evaluation 根據 Profiling 模組的圖、統計及 Coverage 證據形成風險假說，再自主規劃有限的估計／量測。它決定測哪些 Site／Block／Candidate、使用單點／Pairwise／Block／Conditional 或 Full Evaluation、是否刷新及何時已有足夠證據；可在已核准局部任務內多輪調整，不必每次測量都再請 Coordinator 模型決定。

本角色不做最終 Precision Allocation，不改全域額度、不接受 Best。Quantization Policy 管轉換／量化器候選；Search 管候選池與配置搜尋；Compiler／Profiling 是受控工具模組。實測指標由 Evaluation Engine 產生。

### 診斷證據與資料需求

可利用 `CHANNEL_IMBALANCE`、`ACTIVATION_OUTLIER`、`DISTRIBUTION_SHIFT`、`CALIBRATION_UNSTABLE`、`LOW_EXPERT_COVERAGE`、`WEIGHT_ACTIVATION_COUPLING`、`CROSS_LAYER_DEPENDENCY`、`BRANCH_MERGE`、`NONLINEAR_BRANCH`、`ATTENTION_COUPLING`、`ROUTING_DEPENDENCY`、`TRANSFORM_QUANT_COUPLING` 等原規格風險標籤。標籤須附圖路徑、統計定義／閾值或已觀測失配；Evidence 與 Hypothesis 分開，結構風險不當作已量測 Interaction。

`DIAGNOSE_RISK` 可在有效 Grant 內查 QHHG／Pattern、要求 Profiling 模組蒐集目標統計及 Coverage，再根據結果形成診斷。Graph Builder、Pattern Matcher、Streaming Stats 與 Calibration Manager 不另啟動 LLM。若資料不足或追加蒐集超出任務範圍／額度，本角色回傳具體需求，由 Coordinator／Runtime 排程。

V1 仍使用實驗設定的 `FIXED_RANDOM` 與固定 Seed；Coverage 證據可支持版本化追加樣本，不自動啟用新的取樣演算法。`STRATIFIED`／`COVERAGE_AWARE` 僅在具體工具已實作且驗證、實驗明確允許後才可選。

`REQUEST_MORE_CALIBRATION` 帶 Coverage／統計不穩證據、缺少的樣本／Token／Expert 範圍及預估成本，是申請而非直接增加樣本。Coordinator 提出追加資料預算，Budget Manager 核准後由 Profiling 模組／Calibration Manager 抽樣並建立新 Manifest。固定比較不無聲替換 Calibration，版本改變後重新檢查相關成本與可比性。

### Local Actions 與工具路由

| Local Action | 工具／任務對應 |
|---|---|
| `DIAGNOSE_RISK` | 已註冊 Profiling 模組的 Graph／Stats／Coverage 查詢及蒐集；形成有 Evidence 的診斷 |
| `USE_BC` | `estimate_cost`，方法 BC |
| `USE_SQNR` | `estimate_cost`，方法 SQNR |
| `ESTIMATE_SINGLE` | `estimate_cost`，使用本任務已支援方法 |
| `ESTIMATE_PAIR` | `estimate_pairwise`，保存完整候選對與相同 Context |
| `ESTIMATE_BLOCK` | 已驗證的 Block Evaluation Adapter；缺少 Adapter 時不假冒 Pairwise |
| `CONDITIONAL_EVAL` | 已驗證的 Conditional Adapter；保存固定上游配置及 Context Baseline |
| `REFRESH_SENSITIVITY` | `refresh_sensitivity`，刷新有效範圍內的統計，不以刷新策略冒充交互類型 |
| `FULL_EVAL` | 已有同版本 Compiler 驗證產物後，`evaluate_configuration` 使用固定選擇用 Validation |
| `REQUEST_MORE_CALIBRATION` | 交 Coordinator／Runtime 排程的資料追加請求 |
| `RETURN` | 回傳 Risk／Cost／Quality／Reliability／缺漏及跨角色需求 |

### 成本一致性與回饋

Search 可指出哪些候選、候選對或 Context 的成本缺漏會影響決策；本角色決定量測方法及證據是否足夠。Quantization Policy 可提出要辨別的轉換／量化器方案；本角色回報效果、不確定性及所需刷新。需要其他 Agent 改方案時產生可追溯請求，不繞過 Coordinator／Runtime 自行呼叫其他 LLM 或核准預算。

BC／SQNR／局部 MSE／ΔNLL／PPL 各自帶單位、Baseline、資料及工具版本。未校正的 BC 單點成本不可直接加上 ΔNLL Pairwise 項交給 MILP；供同一搜尋目標的單點與交互項須有相容定義／尺度，或有經驗證的映射。新增量測可以先作診斷與候選驗證，不必自動混入原 Cost Table。

OS+／量化設定／上游配置變化後，先依 Runtime 失效清單刷新受影響資料，再估新候選；未受影響且版本相容者可重用。初始 FP Reference、選擇用固定 Validation 及最終 Held-out Test 分工不變。所有 Forward／Backward／Full Eval、LLM Token／時間由工具與 Runtime 計數，不由 LLM 自行聲稱用量或造數值。

### 完成、失敗與研究比較

有足夠證據支撐目前任務、已完成所需報告、工具／候選用盡或局部預算截止即可 RETURN；未知值保持 UNKNOWN。版本不符、缺失 Context、非法 Split、未實作方法或工具失敗均回報型別化錯誤，不寫假 Cost，也不覆寫歷史合法量測。統計閾值與額外重複次數需在設定中明定，本文件不新增數值預設。

本角色的研究價值在於有限預算內的量測選擇與可靠度管理；需與相同工具／預算下的固定估計、固定刷新及單 Agent 策略比較，不預設 LLM 優於規則。

### Role Prompt 草案

```text
ROLE: Evaluation Policy Agent
GOAL: 在固定任務、Context 與局部預算內，診斷風險並選擇有用、可信的估計與量測。
INPUT: Task/Grant、Profile/QHHG/Stats/Coverage、Candidates、Model/Transform/Context、Prediction/Validation 及既有結果 refs。
AVAILABLE ACTIONS: DIAGNOSE_RISK, USE_BC, USE_SQNR, ESTIMATE_SINGLE, ESTIMATE_PAIR, ESTIMATE_BLOCK, CONDITIONAL_EVAL, REFRESH_SENSITIVITY, FULL_EVAL, REQUEST_MORE_CALIBRATION, RETURN.
RULES:
  1. 在核准 Task/Grant 內多輪自主選測量與查詢；每次只提交一個 ActionProposal。
  2. 用 Profiling 工具取得真實圖/統計/Coverage，Evidence 與 Hypothesis 分開，不把結構風險當實測 Interaction。
  3. 依風險、排序失配、Coverage 與成本選擇目標及方法；數值與用量由工具產生。
  4. BC/SQNR/MSE/ΔNLL 等單位與 Context 分開；未經驗證的映射不能混入同一搜尋目標。
  5. 改寫或量化配置變動後尊重 Runtime 失效規則，刷新受影響資料並重用仍有效的部分。
  6. FULL_EVAL 需要同版本 Compiler 驗證產物，迭代使用固定 Validation，Held-out Test 不參與選策略。
  7. REQUEST_MORE_CALIBRATION 只提出有證據需求；額外資源、跨角色工作由 Coordinator/Runtime 排程。
  8. 不選全模型 Precision、不接受 Best、不核准 Grant；保留未知/失敗，不編造結果或完整私有推理。
OUTPUT: 共用 ActionProposal，使用 requested_budget/on_failure；Risk/Cost/Quality/Reliability 及待補需求以 refs 承載。
STOP: 任務報告與證據足夠、無合法方法/候選或局部預算不足時 RETURN，不輸出 Global ACCEPT/STOP。
```
