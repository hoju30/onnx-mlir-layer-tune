# Agentic Mixed-Precision PTQ：整體 Workflow

[文件索引](README.md) · [整體 Workflow](workflow.md)

版本：`v0.2-split.3` · 日期：2026-11-12。沿用 §0、§1、§2、§11、§15、§22、§23 的方法與章號，依本輪授權更新為四 Agent 主架構；歷史來源見 [MIGRATION](MIGRATION.md)。

本文件維護四角色 Ownership、程式模組、分層自治、資料切分與最終產物。專業 Agent 在受授權子任務內多輪決策，Coordinator 負責全域取捨，執行時共同約束由 Runtime 維護。

- active 角色：[Coordinator](agents/coordinator.md)、[Quantization Policy](agents/quantization_policy.md)、[Evaluation Policy](agents/evaluation.md)、[Search](agents/search.md)。
- 程式模組：[Profiling](modules/profiling.md)、[Compiler](modules/compiler.md)。
- 介面、預算核准、狀態與 Cache：[共用契約與 Runtime](shared/contracts_and_runtime.md)。
- **第一階段 OpenRouter＋ReAct**：[整合規格](shared/openrouter_react.md)；四角色共用 [LLM Backend 設定](configs/llm_backend.example.yaml)。
- 圖結構與統計：[QHHG](shared/qhhg.md)；工具提案：[Tools / Capability](shared/tools_and_capabilities.md)。
- 工程落地：[實作與驗收](implementation_plan.md)；研究比較：[實驗與消融](research_plan.md)。

**版本註記**：本版更新角色邊界、局部自治與搜尋策略，以 Global `RUN_SEARCH` 表達搜尋子任務。方法、公式與研究示例值保留來源追蹤；工具是否可用依 CURRENT／V1／FUTURE 與實測 Registry 決定。原始 Markdown 目前不在工作區，本次未重新核驗其 Hash；歷史見 [遷移記錄](MIGRATION.md)。

---

## 0. 已確認的架構決策（Design Decisions）

| ID | 決策 | 結論 |
|---|---|---|
| D-01 | Agent 數量 | **4 個 active 角色**：Coordinator、Quantization Policy、Evaluation Policy、Search；Profiling 與 Compiler 為程式模組 |
| D-02 | Cost Model Agent | **不獨立設置**；策略判斷併入 Evaluation Agent，保留獨立、可測試的 Cost Estimation Toolkit |
| D-03 | Transformation Policy | 歸 **Quantization Policy**，第一版以 **NONE／OS+（Shift + Scale，處理 outlier／distribution shift）** 為主；**Rotation 為可選擴充** |
| D-04 | Quantizer — Symmetry | **固定 Symmetric**（整數量化路徑） |
| D-05 | Quantizer — Signedness | **固定 Signed**（整數量化路徑） |
| D-06 | Quantizer — Calibration Mode | **固定 Static** |
| D-07 | Quantizer — Granularity | **Per-tensor／Per-channel 可選**；第一版不加入 Per-group |
| D-08 | Quantizer — Range | **MinMax／Percentile／MSE／KL 可選**，依權重／啟動值與工具支援情況限制 |
| D-09 | Quantizer — Rounding | **Nearest／Stochastic／Optimized 可選**；`Optimized` 必須有具體演算法，不能只是一個文字選項 |
| D-10 | Precision Ownership | **Search Agent** 決定候選池、策略與重搜範圍，將 INT4–INT8、Posit4/6/8、FP16、BF16 等合法候選交工具計算實際配置；**Quantization Policy** 決定轉換與格式內合法量化細節 |
| D-11 | Search Backend | 首階段以 **MILP＋HiGHS** 為可重現基準；Global `RUN_SEARCH` 委派策略，Local `SOLVE_MILP` 呼叫求解器。`LP_RELAXATION_REPAIR`／`PARETO_BEAM` 待實作驗證後啟用，不要求全部 Backend 同時上線 |
| D-12 | Profiling Representation | 參考 ProGraML 思路，先做 **Quantization-aware Hierarchical Heterogeneous Graph**（暫稱 QHHG） |
| D-13 | Calibration Data | **Profiling 模組**執行取樣／統計／覆蓋分析；**Evaluation Policy** 負責診斷與追加需求，**Coordinator** 提出資源分配，**Runtime／Budget Manager** 授權及保留額度。Quantization Policy 消費資料，不自行採樣 |
| D-14 | Evaluation | 區分 **Estimated Cost** 與 **Measured Quality**；不將不同單位的 BC／SQNR／ΔNLL 直接混合 |
| D-15 | Runtime 現況 | `[CURRENT]` 主要使用 QDQ／Fake Quantization 與編譯器 pass；**尚未具備可據以主張 INT4／Posit 實機加速的低位元 Kernel** |
| D-16 | 目標模型訓練 | **不對目標網路做完整 Fine-tuning／QAT／LoRA**；某些 PTQ 方法可能局部最佳化量化參數或校正權重，必須明確標註 |
| D-17 | Agent 實作 | **四個政策角色**具有各自任務、觀測與局部迴圈，可共用一個模型；Typed Tools 負責數值、圖改寫、求解與驗證 |
| D-18 | Error Compensation | **第一版不獨立設 Agent**；AdaRound 類 Optimized Rounding 歸 Quantization Policy 可調用的子工具，GPTQ／BRECQ／Bias Correction 保留未來擴充 |
| D-19 | 第一階段 LLM 入口與控制策略 | **OpenRouter＋ReAct**：共用模型 `claude-sonnet-5-5`＋四角色 Prompt＋Typed Tools。推論與費用限制待填，細節見 [整合規格](shared/openrouter_react.md) |
| D-20 | 分層 MAS 與局部自治 | **Coordinator 委派子任務與資源提案；專業 Agent 在有效 Grant／局部限制內多輪行動**，每步由 Runtime 驗證。專業角色可回報補測／資料／資源需求，不自行擴權；只有 Coordinator 提出全域接受／停止 |

**主要原則：** Agent 做**規劃、選工具、選候選、資源分配、是否追加實驗**；數值估計、求解、圖改寫、編譯、驗證交給可重現的程式工具。

---

## 1. 研究範圍、目標與非目標

### 1.1 研究目標

1. **Architecture-aware Diagnosis**：結合 ONNX 圖結構、模組角色、Activation／Weight 統計、量化候選差異，定位值得處理的量化風險。
2. **Adaptive Quantization Decisions**：由 Quantization Policy 聯合選擇是否做 OS+，以及格式內的 Granularity／Range Calibration／Rounding。
3. **Interaction-aware Evaluation**：在有限預算內，選擇適當的 BC／SQNR／Gradient／Pairwise／Block／Conditional／Full Evaluation。
4. **Budget-aware Mixed-Precision Search**：Search 選候選池、補測協作、有限已量測交互成本及全域／局部重搜；首先以 MILP＋HiGHS 計算配置，依回饋重新搜尋與驗證。
5. **Reproducible Compiler Integration**：將建議轉為合法的 ONNX-MLIR/QDQ 配置，保存版本、可重現性與錯誤原因。

### 1.2 不在第一版保證的能力

- 真實低位元 CPU／GPU Kernel 的延遲或吞吐量提升。
- 任意自由生成並執行未審查的 Compiler Pass。
- 任意跨過 SiLU、Mul、Softmax、Norm 等非線性邊界的等價轉換。
- 所有量化格式都能套用相同的 Zero-point、Per-channel、KL、Optimized Rounding。
- MoE 路由固定與動態路由結果必然相同。
- Agent 本身已有較佳的效果；需要實驗證明。

### 1.3 主要模型及品質度量

| 模型類別 | 候選實驗模型 | 核心品質度量 | 典型結構風險 |
|---|---|---|---|
| CNN | ResNet18、MobileNetV2；可擴充 EfficientNet | Top-1 Accuracy、Loss、模型輸出誤差 | Residual Merge、Depthwise Conv、Channel Imbalance |
| Dense Transformer | Qwen3-0.6B 等 | NLL／PPL、Logit KL、Block Error | Attention、SwiGLU Gate／Up／Down、Error Propagation |
| MoE | OLMoE 或適當 MoE 模型 | NLL／PPL、Route Agreement、Expert Coverage | Router Shift、Expert Imbalance、Route-dependent Error |

**資源度量：** Estimated Model Size、Estimated BOPs、Calibration／Search／Evaluation Wall-clock、Forward／Backward 次數、候選數、LLM Token／API Cost（若使用）；之後有 Kernel 才追加真實 Latency／Energy。

---

## 2. 全系統組成與 Ownership

### 2.1 元件總覽

| 類別 | 元件 | 性質 | 核心責任 |
|---|---|---|---|
| Agent | Coordinator | Global Policy | 子任務委派、資源提案、全域接受／回滾／停止 |
| Agent | Quantization Policy | Candidate Policy | NONE／OS+ 與格式內粒度、Range、Rounding 的聯合候選 |
| Agent | Evaluation Policy | Evidence Policy | 診斷、追加取樣需求、測量選擇、Refresh、品質與可靠度 |
| Agent | Search | Search Policy | 候選池、缺成本補測協作、有限已測交互、全域／局部重搜 |
| Module | Profiling | Deterministic | Graph／Calibration／數值統計／Coverage，回傳可追溯證據 |
| Module | Compiler | Deterministic | 合法 Rewrite、QDQ、Pass、編譯與驗證，回傳失敗診斷 |
| Tool | Graph Builder | Deterministic | 從 ONNX／ONNX-MLIR 產出 QHHG |
| Tool | Calibration Data Manager | Deterministic | 抽樣、Manifest、Coverage、Data Loader |
| Tool | Statistics / Cost Toolkit | Deterministic | BC、SQNR、Gradient、MSE、Pairwise 等 |
| Tool | Transformation Toolkit | Deterministic | OS+ 參數搜尋／合法改寫；Rotation 後續 |
| Tool | Quantization Toolkit | Deterministic | INT QDQ、Posit Fake Quant、FP16／BF16 |
| Tool | Search Backend | Deterministic | 首先 HiGHS／MILP；所有配置均需限制式與候選有效性檢查 |
| Tool | Compiler Runner | Deterministic | ONNX-MLIR、ORT／模擬、Verifier、編譯報告 |
| Tool | Evaluation Engine | Deterministic | Accuracy／PPL／NLL／Logit KL、統計比較 |
| Store | Experiment Database | Stateful | 每次決策、配置、評分、成本、版本與結果 |
| Store | Artifact Store | Stateful | Model、Graph、Calibration、Stats、Configs、Logs |

### 2.2 高階 Workflow（Mermaid）

```mermaid
flowchart TD
    A[ONNX model + datasets + constraints] --> P[Profiling Module]
    P --> ST[(Versioned State + Artifacts)]
    ST --> C[Coordinator Agent]
    C <-->|Subtask + resource proposal / report| Q[Quantization Policy Agent]
    C <-->|Subtask + resource proposal / report| E[Evaluation Policy Agent]
    C <-->|RUN_SEARCH / report| S[Search Agent]
    Q --> R[Runtime: per-action schema + capability + grant + version checks]
    E --> R
    S --> R
    R --> P
    R --> QT[Transformation + Quantization Tools]
    R --> ET[Estimation + Evaluation Tools]
    R --> SB[Verified Search Backend: MILP + HiGHS first]
    R --> CMP[Compiler Module]
    QT --> ST
    ET --> ST
    SB --> ST
    CMP --> ST
    ST --> Q
    ST --> E
    ST --> S
    C -->|Global ACCEPT or ROLLBACK| R
    R -->|Commit accepted incumbent or rollback| ST
    C -->|STOP after Runtime checks| O[Validated model + config + report]
```

> 箭頭描述受控服務與回饋關係，不是固定順序。專業 Agent 可在子任務內多輪調用核准工具，透過 Runtime 向其他角色提出候選／補測需求；跨任務的新額度須重新授權，Coordinator 不逐步代選每一個專業動作。

**ReAct 執行層：** 四角色共用 OpenRouter Backend，專業角色各自重複 `Observation → ActionProposal → Runtime 驗證／Typed Tool → 新 Observation`，完成後回傳 Report／`RETURN`。Local `RETURN` 不代表全域接受／停止。OpenRouter 不取代 Runtime 檢查；連線與重試細節見 [整合規格](shared/openrouter_react.md)。

### 2.3 初次執行與回饋迭代

**初始化（先重現工具基準）：**

1. 讀入 FP 模型、資料集 Manifest、合法候選全集、預算、實作能力矩陣與四角色政策。
2. Profiling 模組建立 QHHG、固定 Calibration Manifest 與基本統計，保存穩定 Node／Tensor ID。
3. Evaluation Policy 依證據產生風險診斷，使用已可用 BC／SQNR 工具產生初始 Cost Table；重用有效統計，後續追加資料另提需求。
4. 重現固定基準搜尋與驗證，再讓 Search Agent 委派已驗證 Backend 計算候選。Compiler 模組與 Evaluation 工具完成驗證，取得第一組有效配置。

**迭代（子任務可多輪自治）：**

1. Coordinator 讀取已驗證配置、風險、預測／實測失配及剩餘全域 Budget。
2. 依共用 Global Action 委派分析、Quantization、測量或 `RUN_SEARCH` 子任務並提出額度；Runtime／Budget Manager 驗證、保留與授權。
3. 專業 Agent 在授權內多輪觀察及行動；Runtime 每步檢查角色權限、Schema、能力、版本、依賴與 Grant，提交工具結果及 Cache Invalidation。
4. Search 與 Evaluation 透過受控請求協作補成本；Quantization Policy 可依測量回饋修訂候選。超出目標、局部限制或 Grant 時回報需求，不能自增額度。
5. 子任務回傳摘要／候選後，Coordinator 只對通過 Compiler 及完整 Validation 的配置提出全域接受，由 Runtime 原子提交 Incumbent；其餘保留原最佳解。
6. Coordinator 決定下一個子任務或全域停止，最後輸出配置、重現腳本與比較報告。

---

## 11. Calibration／Validation／Test 資料流程

| Dataset | 主要使用者 | 用途 | 注意 |
|---|---|---|---|
| Calibration | Profiling 模組、Quantization Policy、Evaluation 工具 | Range、Stats、BC／SQNR、OS+ 參數搜尋 | 可迭代擴充但需版本化 |
| Agent Selection Validation | Evaluation、Coordinator、Search | 比較候選、選擇下一步、改善 Prompt／Policy | 多輪查看會產生選擇偏差；不能當無偏 Test |
| Held-out Test | 最終評估 | 最終 Accuracy／NLL／PPL 與 Baseline 對比 | 不用於 Agent 中途選策略 |

**Calibration 取樣 Ownership：** Evaluation Policy 根據統計與 Coverage 提出診斷／追加需求；Coordinator 提出資源配置，由 Runtime／Budget Manager 授權；Profiling 模組執行可重現抽樣與統計。Quantization Policy 使用版本化資料，不自行改樣本。

**MoE 額外要求：** 保存每個 Expert 的有效 Token／路由比例，並分別報告 Fix-route 和 Dynamic-route 評估設定。避免把少量 Expert Token 造成的不確定度誤判為低敏感度。

---

## 15. 三個具體工作案例

### Case A：ResNet18 的 Residual Interaction

1. Profiling 模組辨識 Residual Add 並回報統計；Evaluation Policy 依證據標記 `BRANCH_MERGE`、Channel Imbalance。
2. Evaluation 先用 BC／SQNR 建立 Node Cost。
3. 若某個 Branch Pair 可能改變最佳解，要求 `ERROR_CORRELATION` 或 Selective Pairwise；不是全模型暴力枚舉。
4. Search 依更新成本選候選池／重搜範圍，呼叫可用 Backend 真正求解；Compiler 模組建立 QDQ 配置。
5. Full Evaluation 比較 Top-1 Accuracy、Size／BOPs、整輪成本。

### Case B：Qwen3-0.6B 的 SwiGLU Down Input 排序失配

1. Profiling 模組辨識 `Gate → SiLU × Up → Down`；Evaluation Policy 依結構與統計標記 `NONLINEAR_BRANCH`。
2. Evaluation 比較相同候選的 BC 排序與 ΔNLL 排序，發現可能不一致。
3. Evaluation Policy 在子任務額度內選擇已可用的 Gradient-aligned／Block／Gate-Up Pairwise／Conditional Refresh；未實作方法不能選，額外額度交 Coordinator 提案與 Runtime 授權。
4. 若 Down Input 有適合處理的 Channel Shift／Outlier，Quantization Policy 提出 OS+，由 Compiler 模組**先驗證合法變換與 FP 等價性**。
5. Quantization Policy 聯合產生轉換與格式內粒度／Range／Rounding 候選；Search 選候選池與重搜策略，由工具計算 INT／Posit／FP16 的實際配置。
6. 編譯、QDQ 實測 NLL／PPL；記錄 INT4 vs Posit4 的排序是否改善。

### Case C：MoE 路由變化

1. Profiling 模組記錄 Router、Top-k Pattern、Expert Coverage 和每個 Expert 的 Token Count。
2. Evaluation Policy 診斷抽樣不足並提出追加需求，Coordinator 提出資源配置，Runtime 授權後由 Profiling 模組抽樣。
3. Evaluation 以 Fix-route／Dynamic-route 作對照，拆分 Expert 數值誤差與 Routing Change 影響。
4. Search 使用可靠 Cost 選 Expert／Projection 候選與重搜範圍，由 Backend 計算配置；Evaluation Policy 對顯著 Route Shift 候選提出完整驗證。
5. 沒有觀察到 Route Change，不能宣稱完全沒有 Router 風險；只能說在該資料集／配置下未觀察到。

---

## 22. 研究定位與最終產物

### 22.1 核心研究貢獻候選

1. **QHHG-driven Profiling**：以結構、數值、量化特徵產生有證據支撐的風險報告。
2. **Budget-aware Adaptive Evaluation**：在單點、Pairwise、Block、Conditional、Full Evaluation 之間選擇最合適的測量。
3. **Feedback-driven Precision & Transformation Optimization**：Quantization Policy 的轉換／量化候選、Evaluation Policy 的自適應測量與 Search 的配置策略彼此協同。
4. **Agentic Compiler Workflow**：所有決策能落實成合法、可重現的 ONNX-MLIR 產物。

以上是**待實驗證明的研究方向**，不是尚未驗證就可宣稱的論文創新。

### 22.2 最終交付物

- `best_config.json`：模型每個量化位置的 Format、Quantizer 設定、Transformation 與約束。
- `model_quantized.onnx` 或可用的 ONNX-MLIR Artifact（視目前 Compiler 路徑）。
- `calibration_manifest.json`、`graph.json`、`profile_report.json`。
- `cost_table.parquet/json`、`pairwise_interactions.json`、`search_report.json`。
- `evaluation_report.json`：完整品質、資源估計、統計不確定性及實驗成本。
- `agent_trace.jsonl`：所有 Agent Action、Evidence、工具輸出與錯誤。
- `reproduce.sh`／實驗設定與版本資訊：能從同樣輸入重現最終結果。

---

## 23. 實作時的最高優先原則（TL;DR）

1. **不要讓 LLM 取代 BC／SQNR、MILP 或 Evaluation Engine。**
2. **先做可重現 Baseline，再做 Agent 的動態決策。**
3. **Evaluation Policy 管診斷與測量；Quantization Policy 管聯合候選；Search 管搜尋策略；Profiling／Compiler 模組執行統計與合法轉換。**
4. **Quantization Policy 的轉換第一版以 NONE／OS+ 為主；Rotation 為後續候選。**
5. **格式內整數量化第一版固定 Symmetric／Signed／Static，只開放 Granularity／Calibration Range／Rounding，暫不加入 Per-group。**
6. **Cost Model 保留為工具庫，不另設一個有重複職責的 Agent。**
7. **Agent 必須尊重真實工具能力、統計快取失效與資料切分。**
8. **沒有實際低位元 Kernel 前，不宣稱量化必然改善硬體延遲。**
9. **以相同模型、資訊、工具、候選全集與總 Budget 比較四 Agent 與 Search 策略併 Coordinator 的三 Agent；Rule-based／Single-Agent 為輔助基準，LLM 通訊與重試計入成本。**

**一句話定義：** 本 Framework 以 **QHHG＋數值統計**為證據，由 **Coordinator、Quantization Policy、Evaluation Policy、Search** 組成分層 MAS；專業角色在授權額度內多輪自治，交工具完成計算，依驗證回饋共同改善混合精度 PTQ 配置。

---
