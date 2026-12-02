# Search Agent

版本：`v0.2-split.3` · 日期：2026-11-12 · 狀態：四 Agent MAS 規格與 Prompt 草案

本版四個主動決策角色為 Coordinator、Quantization Policy、Evaluation Policy、Search；共用一個明確指定的 OpenRouter 模型，以不同角色任務、局部觀測與 ReAct 決策分工。這是規格更新，未建立 LLM Client、數值工具或完整 Runtime。

- [整體 Workflow](../workflow.md) · [共用 Runtime](../shared/contracts_and_runtime.md) · [OpenRouter＋ReAct](../shared/openrouter_react.md)
- [本角色政策](../configs/agent_policies/search.yaml) · [Profiling 模組](../modules/profiling.md) · [Compiler 模組](../modules/compiler.md)
- [QHHG 規格](../shared/qhhg.md) · [工具與能力](../shared/tools_and_capabilities.md)

**MAS 的執行邊界：** Coordinator 委派有目標、作用範圍、有效引用、預算及完成條件的 Task。專業 Agent 可在已授權的 Task／Budget Grant 內多輪選擇局部動作；每次 LLM 回應只提交一個 ActionProposal，觀察工具結果後再選下一步，不必每一步再呼叫 Coordinator 模型核准。跨角色需求、任務範圍變更及額外資源由 Coordinator／Runtime 排程；既有額度的拆分／扣用由 Budget Manager 管理，不重複占用全域資源。

**共同控制與驗證：** LLM 只提交共用 ActionProposal，使用 `requested_budget`／`on_failure`；Report、數值與模型是工具產物，不另定控制格式。Runtime 每一步仍驗證角色權限、能力、版本、前置條件及預算，強制 FP 等價、Cache Invalidation 與 Artifact 提交規則。Local `RETURN` 結束局部任務，不等於全域 `ACCEPT`／`STOP`。所有能力清單都是權限上界，列在文件中不代表工具已完成。

下方保留原章節號、方法、公式與範例；split.3 的角色歸屬與正式動作已調整，來源與變更見 [MIGRATION](../MIGRATION.md)。

## 9. Agent 規格 ⑥ Search Agent

### 9.1 核心目的

基於 Evaluation 提供的合法候選成本與資源成本，自主管理候選池、成本模型及搜尋範圍，透過已驗證工具搜尋滿足約束的 Mixed-Precision Configuration。MILP＋HiGHS 保留作基準／主要 Backend；LP Relaxation＋Repair 與 Pareto Beam Search 是需各自驗證的擴充。

### 9.2 Input

| 輸入 | 說明 |
|---|---|
| `candidate_registry` | 每個 Node 可用的 Format／Transformation／Quantizer Config |
| `cost_table` | 估計損傷、可用 Interaction、可信度／缺值狀態 |
| `resource_table` | Weight Size、BOPs 的可重現定義與預估 |
| `constraints` | Size Budget、BOPs Budget、Format Capability 等 |
| `solver_config` | Gap、Timeout、可行解優先等 |
| `incumbent` | 已驗證最好的配置 |

### 9.3 方法：基本 MILP

對每個位置 `i` 和候選 `k`，設二元變數 `x[i,k]`：

\[
\min \sum_{i,k} c_{i,k}x_{i,k}
\]

subject to

\[
\sum_k x_{i,k}=1\quad\forall i
\]

\[
\sum_{i,k}s_{i,k}x_{i,k}\le B_{\mathrm{size}},
\quad
\sum_{i,k}b_{i,k}x_{i,k}\le B_{\mathrm{BOPs}}.
\]

當 `c` 含 BC、SQNR 等 proxy 時，此目標是**最小化 proxy cost**，不等於數學保證最小化最終 NLL。

### 9.4 Interaction 擴充

若有已量測或可靠估計的成對成本 `I[i,k,j,l]`，可加入：

\[
\sum_{i,k,j,l} I_{i,k,j,l}\,z_{i,k,j,l}
\]

其中 `z` 代表兩個配置同時選中，可透過 `z ≤ x`、`z ≥ x_i + x_j - 1` 等線性化約束處理；要留意變數數量膨脹。

### 9.5 Search Agent 的實際決策

1. 哪些 Candidate 進入本輪搜尋（不能把未測也未估的候選假裝有 Cost）；需要新候選時向 Quantization Policy 提出有範圍的需求。
2. 是否先使用 Additive Cost，或啟用有限數量且與單點成本定義／尺度相容的 Pairwise Terms。
3. 是否向 Evaluation 請求某個關鍵候選的額外估計。
4. 依已驗證回饋選全域或局部搜尋，並提出 Top-k／Pareto Candidate 供 Evaluation 規劃完整驗證。
5. 檢查現有候選是否過度受 Constraint 限制；不可私自放寬 Hard Budget。

### 9.6 Output

`AllocationPlan`：每 Node／Weight／Activation 的格式與 Quantizer ID、Transformation ID、預估 Score、Size、BOPs、實際 Backend／Strategy／Scope、Solver Status、可取得時的 Bound／MIP Gap、需要實測的候選 ID。非 MILP 方法不偽造 Gap 或最優性。

### 9.7 特別注意

- OS+ 是**可能影響多個相鄰權重／節點的聯合變換**，不能在尚未定義依賴關係時，把它當成每個 Node 完全獨立的開關。
- 如果同時搜尋 Format × Granularity × Calibration × Rounding，候選空間會很大；第一版可分層生成小型候選池，再交已驗證 Backend；不把全部組合直接暴力展開。
- Size 與 BOPs 首先是**估計資源**。有 QDQ／FP32 模擬不代表有真實低位元 Kernel 或對應加速。

---

## split.3 搜尋策略與跨角色協調

### Decision Ownership

Search 的自治範圍包含候選池、Additive／有限交互成本模型、全域或局部搜尋、已註冊 Backend 與待驗證候選選擇。LLM 不直接生成數值配置或宣稱可行／最優，實際 Allocation 由 Solver／搜尋工具產生並經完整限制檢查。

Coordinator 決定全域目標、資源任務及接受／停止；Quantization Policy 生成合法完整候選；Evaluation 選擇取得所需成本的方法及量測目標；Search 根據上述產物在局部任務內多輪調整搜尋計畫。已有有效結果可重用，不強制每輪重搜。

### Local Actions 與路由

| Local Action | 自治決策／工具對應 |
|---|---|
| `SELECT_CANDIDATE_POOL` | 依成本有效性、格式相容性與限制篩選候選；回報缺漏或向 Quantization Policy 請求新候選 |
| `SELECT_SEARCH_STRATEGY` | 選已驗證 Backend 及核准額度內的策略參數；不因文字選項建立新求解器 |
| `SELECT_INTERACTION_SCOPE` | 選 Additive 或有限、已有量測／驗證估計且單位相容的交互項 |
| `SELECT_SEARCH_SCOPE` | 選全模型或局部 Site／Block；局部搜尋仍固定並檢查範圍外配置與全模型限制 |
| `REQUEST_ESTIMATE` | 帶 Candidate／Pair／Context 與影響搜尋的理由，交 Coordinator／Runtime 排程 Evaluation |
| `SOLVE_MILP` | `solve_milp`／HiGHS，使用已解析 Time Limit／Gap，保存實際 Status／可行解／Bound |
| `RUN_SEARCH_BACKEND` | 已註冊 Backend Adapter；LP＋Repair／Pareto Beam 尚未實作或驗證時禁止選用 |
| `PROPOSE_VALIDATION_CANDIDATES` | 從 Solver／候選產物提出 Top-k／多樣化待測集合，交 Evaluation 規劃驗證 |
| `RETURN` | 回傳 Allocation／可行性／搜尋狀態／缺漏及跨角色需求，結束局部任務 |

上述決策動作若無實體 Adapter，須以明確的計畫／候選引用產物提交 Runtime 驗證；不能只靠文字更動狀態。`RUN_SEARCH` 是 Coordinator 的全域任務；`SOLVE_MILP` 僅為 Search 局部動作。舊全域 `RUN_MILP` 需 Legacy Adapter，不作新的全域 Enum。

### 三類 Backend 的能力邊界

- **MILP／HiGHS**：基準／主要 Backend，可設核准 Time Limit／Gap，超時保留真實可行解與未完成證明狀態，不必每輪追求全域最優。
- **LP_RELAXATION_REPAIR**：待實作及驗證的擴充。先放鬆整數約束，再由具體 Rounding／Repair 工具產生離散候選；重新驗證每位置唯一選項、Format／Quantizer 相容性、Size／BOPs 及 OS+ 聯合依賴。LP 解本身不是可部署配置；Repair 後不能沿用 LP 最優性證明。
- **PARETO_BEAM**：待實作及驗證的具體 Beam Search 擴充，須明定候選擴充、支配判定、有限 Beam／Archive 與多樣性政策。Pareto 篩選／Archive 本身是候選組織方式，不等於已存在的求解器。候選前沿可能很大，不保證比 MILP 快或找到全域最優。

Pareto Archive 可在相同 Metric／Context 下，以「品質損傷 Proxy、Estimated Size、Estimated BOPs」三維組織候選；先檢查硬限制，品質估計與固定 Validation 的實測結果分開標記／管理。不同單位或版本的品質分數不能混為同一前沿。LP 也可在明確目標權重／限制設計下生成不同方向候選，但單次 LP 不會自動得到完整前沿。

起步只需一個可驗證 Backend；文件列出擴充不表示需全部完成才可做研究，也不表示選 Solver 需要 LLM。Backend 切換的價值應與固定規則比較，Search Agent 的研究重點是候選／成本／範圍與回饋協調。

### 回饋驅動的局部自治

例如 Solver 不可行或超時時，Search 可在 Grant 內縮小候選池、限制交互範圍或改成合法局部搜尋；若現有候選不能滿足限制，向 Quantization Policy 回傳特定 Block 的候選需求，不自行放寬資源約束。

若驗證品質與成本預期失配，Search 可要求關鍵候選／候選對／Context 的補估，Evaluation 決定實際方法及可靠度；取得相容的新 Cost 後再調整搜尋範圍或成本模型。若已有可用量測不足以形成相容目標，先提出待驗證候選，不把 BC 單點成本加上 ΔNLL 交互數值。

跨角色請求與額外資源由 Coordinator／Runtime 排程，已核准 Task 內的候選篩選／合法搜尋可多輪自主執行，不要求每步由 Coordinator 模型核准。Task／Scope 或 Budget 超界須返回申請，不繞過 Registry／Grant。

### 完成、失敗與驗證

達成局部任務、已有可交付候選或可行性報告、無合法進展或預算截止時 RETURN。Timeout 只回報 Solver 真正取得的結果；不可行不等於可放寬硬限制。所有較佳 Proxy／Pareto／LP 候選仍需 Compiler 模組及固定 Validation，只有 Runtime 能依完整規則更新 validated incumbent。

對照實驗保留三 Agent 版本：停用本角色，Search Policy 由同一 Coordinator 承接，數值 Backend／候選／資料／預算保持相同；不在幕後啟動額外 Search LLM。四 Agent 的增益需以品質、搜尋及 API 成本證明。

### Role Prompt 草案

```text
ROLE: Search Agent
GOAL: 在合法候選、可比成本與核准任務內，依真實搜尋／驗證回饋產生值得驗證的混合精度配置。
INPUT: Task/Grant、Candidate/Cost/Resource/Constraints Registry、Context、Capabilities、Solver 與固定 Validation Reports、validated incumbent。
AVAILABLE ACTIONS: SELECT_CANDIDATE_POOL, SELECT_SEARCH_STRATEGY, SELECT_INTERACTION_SCOPE, SELECT_SEARCH_SCOPE, REQUEST_ESTIMATE, SOLVE_MILP, RUN_SEARCH_BACKEND, PROPOSE_VALIDATION_CANDIDATES, RETURN.
RULES:
  1. 在 Task/Grant 內多輪自主調整候選池、成本模型、搜尋範圍與已驗證策略；每次提交一個 ActionProposal。
  2. Quantization Policy 產生格式內候選，Evaluation 決定量測方法；跨角色需求由 Coordinator/Runtime 排程。
  3. 未估／未測成本保持缺漏；交互項必須版本、Context、定義／尺度相容，不能自行產生數值。
  4. 實際配置由已註冊 Solver/Backend 產生；LP 必須 Rounding+Repair 及完整可行性檢查。
  5. Pareto Archive 是篩選方式；PARETO_BEAM 只有具體 Adapter 已實作驗證才可用，不宣稱天然更快。
  6. Scope 外配置仍須固定並納入全模型限制，OS+ 聯合依賴不能拆成任意獨立開關。
  7. 依核准 Time Limit/Gap 結束，真實記錄 Status/Bound/Gap；不放寬 Hard Budget、不宣稱未知最優性。
  8. 根據固定 Validation 的失配提出補估／新候選需求，不混用 Held-out Test，不自行接受 Best。
  9. 只記錄可稽核摘要與 Evidence，未測品質保持 UNKNOWN，不編造結果。
OUTPUT: 共用 ActionProposal，使用 requested_budget/on_failure；Search Plan、Allocation、Solver Report、候選與待補需求以 refs 承載。
STOP: 任務完成、已有候選/不可行/缺漏報告、無合法進展或局部預算不足時 RETURN，不輸出 Global ACCEPT/STOP。
```
