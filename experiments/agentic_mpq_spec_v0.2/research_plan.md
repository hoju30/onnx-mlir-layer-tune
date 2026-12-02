# 研究比較、消融與實驗設定

[文件索引](README.md) · [整體 Workflow](workflow.md)

版本：`v0.2-split.4` · 日期：2026-11-27。沿用 §18、§21 及 §18.5 成本記錄，更新四 Agent 主架構與 4 vs 3 核心消融；split.4 改寫 H3（§18.4）。來源與歷史見 [MIGRATION](MIGRATION.md)。

本文件集中維護 Baselines、Ablations、評估指標、待驗證假設與實驗設定入口。

- 可調實驗值：[experiment.example.yaml](configs/experiment.example.yaml)。
- 四角色政策：[configs/agent_policies](configs/README.md)；四角色與 Profiling／Compiler 模組入口見 [文件索引](README.md)。
- LLM 入口與控制策略已定為 [OpenRouter＋ReAct](shared/openrouter_react.md)；模型與推論政策共用 [llm_backend.example.yaml](configs/llm_backend.example.yaml)，model_id 已指定 `claude-sonnet-5-5`，費用／資源上限仍待填。
- 本範例的模型名稱、50 個 Calibration Samples、1,000 個 Validation Samples、0.70 比例與 7,200 秒等數值沿用原規格示例，不表示已在使用者環境驗證。
- 主比較為四 Agent vs Search 策略併 Coordinator 的三 Agent，保留 Quantization／Evaluation Policy。固定資訊、工具、合法候選全集、資料與總預算，記錄角色／設定版本，不把規格架構本身當成成效證據。

---

## 18. 實驗設計與消融（Ablation Plan）

### 18.1 主比較與 Baselines

1. **Fixed BC＋MILP**：不使用 Agent、固定 estimator。
2. **Fixed SQNR＋MILP**：不使用 Agent、固定 estimator。
3. **Rule-based Diagnostic／Refresh**：使用相同工具但以固定規則選擇。
4. **Single-Agent Controller**：單一 Agent 對所有工具做決策。
5. **四 Agent 主方案**：Coordinator＋Quantization Policy＋Evaluation Policy＋Search；三個專業角色在受授權子任務內多輪自治，Coordinator 處理全域取捨。
6. **三 Agent 核心消融**：Coordinator 吸收 Search 的候選池／補測協作／重搜策略；Quantization Policy、Evaluation Policy 及同一組搜尋工具保留，不以刪除自適應測量能力製造差異。
7. **固定 Evaluation Policy 消融**：保留四角色其餘能力，以固定規則替代診斷／測量選擇政策，驗證自適應 Evaluation 的貢獻。
8. **Oracle／Exhaustive 小規模上限**（若可負擔）：少數 Node／候選完整枚舉，作為 Search Regret 參照，而不是大模型完整搜索的必備基線。

H3 的比較對象（預設規則、人工調整規則、非 LLM 自適應搜尋、Agent）、評估集、指標與判定標準另見 [evaluation_spec.md](evaluation_spec.md)；上列 1–3 項是其中規則式基準的早期寫法。

主比較先固定同一種已驗證搜尋 Backend，例如 MILP＋HiGHS。LP_RELAXATION_REPAIR／PARETO_BEAM 待實作驗證後作方法消融，不與 Search Agent 是否獨立同時改變，避免混淆歸因。

### 18.2 關鍵 Ablations

| Ablation | 比較問題 |
|---|---|
| `-Graph` | 不用架構／Pattern，只有 BC／SQNR 統計，是否下降？ |
| `-NumericalProfile` | 不用數值統計，只靠結構是否足夠？ |
| `-SelectiveInteraction` | 不做 Pairwise／Block，是否更常選錯配置？ |
| `-AdaptiveRefresh` | 固定刷新 vs 按需刷新，成本與品質如何？ |
| `-OS+` | 是否有獨立於 Precision 提升的收益？ |
| `-QuantizerSearch` | 固定量化器 vs Agent 選 Granularity／Range／Rounding |
| `-Feedback` | 一次性配置 vs 多輪帶回饋搜尋 |
| `-SearchAgent`（主比較） | 四 vs 三 Agent；Search 策略併 Coordinator 後，在同資訊／工具／總 Budget 下是否改變品質與成本？ |
| `-AdaptiveEvaluationPolicy` | 同測量工具下，以固定規則替代診斷／測量選擇，是否更常誤判候選或浪費評估？ |
| `-LocalAutonomy`（選做） | 同動作與總 Budget 下，專業角色多輪自治相對 Coordinator 逐步調度的效果與通訊成本？ |
| `-MultiAgent` | 四角色相對同工具／資訊／Budget 的單 Agent／規則基準，分工是否值得額外開銷？ |

### 18.3 評估方式

- **品質：** CNN Accuracy、LM／MoE PPL／ΔNLL；相同 Held-out Test 最終比較。
- **資源：** Estimated Size／BOPs（統一定義，含或不含 Scale Metadata 須註明）；日後有 Kernel 才追加真實 Latency。
- **搜尋效率：** 到達某品質門檻所需 Forward、Backward、Full Eval 次數、總 Wall-clock、LLM Token、無效動作率。
- **Estimator 品質：** Candidate Spearman／Kendall、Top-k Recall、Pairwise Interaction 符號與排序一致性、不同 Model 的泛化。
- **Agent 決策品質：** 合法 Action 比例、受支持風險的召回、錯誤診斷、重複／無效 Tool Calls、改善量／成本。
- **公平性：** 相同底模、推論／路由政策、資料分割、合法候選全集、工具、資訊可及性、初始校準樣本與 Seed；自適應選中的實測子集／順序可不同，不能為三 Agent 或單 Agent 人為隱藏 Search 所需資訊。
- **預算：** 所有角色共用相同總 LLM／數值評估上限與整個 Run 的提案步數上限，計入角色 Prompt、通訊、重新閱讀狀態、失敗及 Retry。允許三 Agent／單 Agent 在同額度內多次決策，避免把更多嘗試誤認為 MAS 效益；分別呈現相同計算 Budget 與相同 Wall-clock Budget 比較。
- **分工歸因：** 主比較只改 Search 策略是否獨立；Backend、候選工具與 Evaluation Policy 不同時更換。除最終品質，報告達標成本、缺成本補測價值、無效／重複動作、局部子任務及通訊成本。

### 18.4 研究假設（需實驗驗證，非已成立結論）

- H1：Structure-aware Profiling 提高高風險位置辨識與額外測量的有效性。
- H2：Selective Pairwise／Conditional Refresh 比一律單點估計，在相同 Budget 下減少錯誤 Precision Ranking。
- H3（2026-11-27 改寫）：在不逐模型人工調整的前提下，Agent 依**同一次 Run 內**的回饋，決定規則式流程留給人的設定，包括權重／Activation 格式（含 Posit (N, ES)）、量化器設定（Rounding、Range、對稱性、Granularity、OS+）、估計器與校準量，以及驗證與停止時機。估計器與校準量是**整個模型選一個**：每次估計對所有 site 產生一張成本表，MILP 一次只用一張表；不逐層混用不同估計器，因為各估計器的單位不同（BC：梯度加權的 CE 曲率；SQNR：logit 平方誤差；HAWQ：Hessian trace 乘權重誤差），加總沒有意義。這也和人用規則式流程時的決定粒度相同。預期結果有三點：
  1. 品質接近逐模型人工調整的規則；
  2. 成本（LLM 費用＋工具時間）可控，並與人工調整所需的實驗對照；
  3. 重跑之間穩定。

  原寫法是「Agent 依回饋選 OS+／Quantizer Config／Precision，優於固定策略」。改寫的原因：本研究以系統與方法為主，Agent 的角色是接手規則式流程中繁瑣的逐模型決定，而不是在單一模型上勝過看過結果才調好的規則。
  - **比較對象：**
    - **預設規則**：事前定好、所有模型共用同一套。這是不調整時的水準，也是 H3 的主要對照。
    - **人工調整規則**：逐模型、看過實驗結果後調整，只作上限參考，並記錄調整用了幾次實驗與多少時間。例如 Qwen3 的 C 組，是看過 A／B／C／D 四組規則式結果後才定的格式。
    - **非 LLM 自適應搜尋**：同樣的工具與預算，用固定程序做選擇，例如逐一預覽量化器、選預覽值最低的。用來檢驗是否需要 LLM 推理。
  - **主要指標：差距縮小比例** G = (預設規則 − Agent) ／ (預設規則 − 人工調整規則)。以 Loss／NLL 計；Accuracy 類指標先換號再算。G = 100% 表示追上人工調整規則。
    - 同一設定至少重跑 3 次，逐次報告 G，再報告中位數與最差值。
    - 另外報告成本、失敗原因（哪一個決定出錯），以及 test 上的逐樣本配對差。
  - **判讀：**
    - 不要求 G 超過 100%。G 的高低與穩定度是主結果。
    - 若非 LLM 自適應搜尋達到同等的 G，如實報告 LLM 推理的額外增益有限。
    - 在單一模型上，人工調整規則按定義很難被超越；Agent 的優勢應出現在最佳設定隨模型改變的情況，所以要跨多個模型評估。
  - **前提：**
    - Agent 的經驗只來自同一次 Run，不做跨 Run 累積。
    - 工具說明只寫定義、機制與成本，不寫在評估模型上實測得到的結論。
    - Prompt 凍結後（`agentic-mpq-roles/0.39`：2026-11-29 補上 posit 機制說明、activation 大小診斷、run_facts 的格式家族與預覽審查後凍結；0.36–0.38 為前幾版），在開發過程沒用過的模型或資源設定上評估。
- H4：Agent 透過節省無效 Evaluation 的成本，取得更佳 Quality–Search Cost Pareto Front。
- H5：在相同模型／資訊／工具／總 Budget 下，獨立 Search Agent 的候選池與補測協作能否抵銷通訊開銷，優於 Search 策略併 Coordinator 的三 Agent；若沒有增益應如實呈現。

### 18.5 OpenRouter＋ReAct 的公平性與成本記錄

- 四 Agent、三 Agent 與 Single-Agent 使用相同共用 model_id、推論參數與可比路由政策；角色差異由版本化 Prompt／工具權限表示。記錄請求 model_id、實際回應模型及 Provider、角色、子任務／父任務、Prompt／Policy 版本與 Hash、推論參數、請求／回應識別及失敗狀態。
- 每次嘗試記錄輸入／輸出 Token、API Cost、Retry／錯誤與是否得到合法 Action；缺失用量或費用標 UNKNOWN，不填零或臆測價格。API Cost 上限及其他尚未指定值留待實驗設定填入。
- 總 Wall-clock 包含 API 等待、Timeout、Retry 與退避等待；成本納入成功、無效回應、失敗及跨角色通訊。分別保存局部任務用量與全域合計，依同一 Ledger 結算，不因父／子任務重複計費或漏計；未知 API 用量／費用待對帳，不能假設零成本。
- 不得 silent fallback 到另一模型或 Provider，使消融差異混入 Backend 變動。若依明確政策發生切換，須逐次標記、另列失敗與成本，並分組報告；不能無聲混入相同 Backend 的主比較。

具體 API 欄位、重試與路由邊界以 [OpenRouter＋ReAct 整合規格](shared/openrouter_react.md) 為準。本節規定未來實驗記錄，沒有宣稱本次已連線或取得研究結果。

---

## 21. 最小可執行實驗規格（Example Experiment YAML）

本節的 YAML 已獨立維護於 [experiment.example.yaml](configs/experiment.example.yaml)。

該檔保存原示例的模型、資料、候選方法與數值，並加上拆分後的設定引用；讀取語義見 [設定說明](configs/README.md)。

> 本設定**只是配置示例**：例如 ImageNet 的 `test` 路徑、各格式目前的真實支援程度與 7,200 秒上限，都必須依你的實驗環境填入；不可將 YAML 視為已可直接執行的現成設定。

---
