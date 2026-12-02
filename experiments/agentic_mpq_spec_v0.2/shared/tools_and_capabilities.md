# Typed Tools 與 Capability Registry

[文件索引](../README.md) · [整體 Workflow](../workflow.md)

來源：原始 v0.2 的 §13。保留原章節編號以便追蹤；split.3（2026-11-12）另增四 Agent 的工具分工與受控 Search Backend 契約。

工具 API 是 deterministic 計算／求解／編譯工作的建議契約；角色負責選擇與規劃，實作需 Adapter 連接既有程式。

- 機器可讀範例集中於 [capability_registry.example.yaml](../configs/capability_registry.example.yaml)，使用方式見 [設定說明](../configs/README.md)。
- 本文 §13.1 保留原規格的 Registry 示意；它是歷史說明範例，不是已驗證能力快照，也不是拆分版 YAML 的完整載入格式。後續可調設定以獨立 YAML 維護。
- Graph API 的詳細來源、回應欄位與驗收見 [QHHG §24.9](qhhg.md)。
- Action 與工具路由、Preflight、預算核准及失敗處理見 [共用 Runtime](contracts_and_runtime.md)。

所有 API／Registry 均是實作規格或範例。本次整理沒有探測研究程式庫或安裝工具，不能據此宣稱某一格式、量化方法或 Kernel 已可使用。

---

## 13. Agent Tools / API 初版介面

以下是**建議的 typed tool contracts**，與現有程式名稱不一定相同；實作時要建立 Adapter 連接原有 pass／腳本。

```python
# Python-like interface contracts; illustrative, not existing imported APIs.

def build_quant_graph(model_ref: str) -> GraphReport: ...
def prepare_calibration(dataset_ref: str, strategy: str, budget: dict, seed: int) -> CalibrationManifest: ...
def collect_profile(model_ref: str, calib_ref: str, targets: list[str]) -> ProfileReport: ...
def detect_architecture_patterns(graph_ref: str) -> PatternReport: ...

def propose_os_plus(target_id: str, profile_ref: str, search_budget: dict) -> TransformProposal: ...
def apply_transform(model_ref: str, proposal_ref: str) -> ModelArtifact: ...
def validate_fp_equivalence(model_a: str, model_b: str, calib_ref: str, tolerances: dict) -> CheckReport: ...

def quantize_candidate(model_ref: str, candidate_cfg_ref: str, calib_ref: str) -> ModelArtifact: ...
def estimate_cost(method: str, candidate_keys: list[str], context_id: str) -> CostReport: ...
def estimate_pairwise(pair_keys: list[tuple[str, str]], context_id: str, metric: str) -> PairwiseReport: ...
def refresh_sensitivity(model_ref: str, context_config_id: str, calib_ref: str) -> StatisticsReport: ...

def solve_milp(cost_ref: str, resource_ref: str, constraints_ref: str) -> AllocationReport: ...

# Split.3 proposed wrapper; requires an implemented, verified backend adapter.
def run_search_backend(problem_ref: str, backend_id: str, search_scope_ref: str,
                       budget_limits_ref: str) -> SearchReport: ...

# Optional extensions; unavailable until implementation and capability checks pass.
def solve_lp_relaxation(problem_ref: str, budget_limits_ref: str) -> RelaxationReport: ...
def round_and_repair(relaxation_ref: str, constraints_ref: str) -> AllocationReport: ...
def pareto_beam_search(problem_ref: str, search_scope_ref: str,
                       budget_limits_ref: str) -> SearchReport: ...
def compile_and_verify(model_ref: str, config_ref: str, target: str) -> CompileReport: ...
def evaluate_configuration(model_ref: str, config_ref: str, dataset_split: str, metrics: list[str]) -> EvaluationReport: ...
```

### 13.1 Capability Registry 示例

```yaml
capabilities:
  formats:
    INT4: {fake_quant: true, kernel_acceleration: false}
    INT8: {fake_quant: true, kernel_acceleration: false}
    Posit4: {fake_quant: true, kernel_acceleration: false}
    FP16: {fake_quant: true, kernel_acceleration: unspecified}
  transforms:
    NONE: {enabled: true}
    OS_PLUS: {enabled: false, stage: V1_IMPLEMENTATION}
    ROTATION: {enabled: false, stage: FUTURE}
  quantizer:
    symmetry: [SYMMETRIC]
    signedness: [SIGNED]
    calibration_mode: [STATIC]
    granularity: [PER_TENSOR, PER_CHANNEL]
    calibration_method: [MINMAX, PERCENTILE, MSE, KL]
    rounding: [NEAREST, STOCHASTIC, OPTIMIZED]
  estimators: [BC, SQNR]
  search_backend: HIGHS_MILP
```

> 這是**示意 Registry，不是對目前程式功能的實測宣告**。例如 `rounding: OPTIMIZED` 在 AdaRound Tool 尚未實作前，需另外以 `enabled: false` 或具體算法白名單禁止調用；實際 Runtime 能力應在啟動時自檢。`kernel_acceleration: false` 反映本研究目前尚未完成自有低位元 Kernel 的前提，不等於宣稱所有系統 Backend 都沒有相應支援。

### 13.2 四 Agent 與工具模組的路由（split.3 新增）

| 決策 Owner | 工具／模組 | 執行內容 |
|---|---|---|
| Coordinator 排程；Evaluation Policy 選診斷需求 | [Profiling 模組](../modules/profiling.md) | Graph Builder／Matcher／查詢、Calibration Manager、Streaming Stats、Coverage Report |
| Quantization Policy | Transformation／Quantization Toolkit | 產生合法 OS+ 與格式內量化器候選，數值參數由具體演算法計算 |
| Quantization Policy 或 Coordinator 的已授權任務 | [Compiler 模組](../modules/compiler.md) | 合法改寫、FP 等價、QDQ、Pass、Build／Verify、依賴失效報告 |
| Evaluation Policy | Statistics／Cost Toolkit、Evaluation Engine | BC／SQNR、相容的 Pairwise／Block／Conditional、固定 Validation 上的實測品質 |
| Search | Search Toolkit／已驗證 Solver | 根據候選池、成本模型、搜尋範圍與硬限制，計算真實配置與搜尋狀態 |

Profiling／Compiler 不註冊 Agent Prompt、不進 OpenRouter 選角。工具結果由 Runtime 版本化提交；任何 Agent 都不能關閉強制合法性／版本／等價／預算檢查。跨 Agent 補測使用 [任務需求協定 §25.14](contracts_and_runtime.md)，不以自由文字直接執行工具。

### 13.3 Search Problem、Backend 與結果有效性（split.3 新增）

`run_search_backend` 是提議的統一 Adapter，並非本次已實作函式。`problem_ref` 指向不可變的 SearchProblem Artifact，至少包含 Model／Graph／Calibration／Context refs、有限合法候選池、Cost／Resource／Constraints refs、目標方向與單位、Additive／有限 Pairwise 模型、格式與聯合變換依賴、已驗證 Incumbent ref。缺失成本必須標記 UNKNOWN，不能當 0 或由 LLM 補造。`search_scope_ref` 保存全域／局部位置、凍結配置與合法邊界；縮小候選池或凍結位置也需保留一個可行起點或明確回報 INFEASIBLE。

| Backend ID | 具體契約 | 本版狀態 |
|---|---|---|
| `MILP_HIGHS` | 保留 MILP＋HiGHS 基準；有限時間／求解參數；回傳 solver status、實際可行解及可用 bound／gap | 保留基準設計，工具是否可執行仍須啟動驗證 |
| `LP_RELAXATION_REPAIR` | 對相同問題作合法 LP relaxation，回傳分數解；再以具體 rounding／repair 演算法產生並檢查離散配置 | 擴充提案，未實作／驗證前停用 |
| `PARETO_BEAM` | 明定候選擴展、非支配篩選、尺度／多樣性策略及有界 beam／archive；回傳有限的離散配置 | 擴充提案，未實作／驗證前停用 |

§13.1 的歷史名稱 `HIGHS_MILP` 在新設定中統一為 `MILP_HIGHS`，需由舊 Registry Adapter 顯式映射。三個 Backend 不要求全部完成才能啟動；第一個增量只需一種已驗證的 Backend，Search 的自治可先體現在候選池、補測需求與重搜範圍。

- 所有 Backend 遵守 `experiment.search.solver_limits`、有效任務 Grant 與剩餘 Wall-clock；必要的時間、呼叫／擴展次數、候選數等上限須在執行前解析為有限值，不自行捏造數字。Solver gap 只描述該代理目標的求解品質，不能當成 Accuracy／PPL 保證。
- LP 分數解不能直接編譯；rounding／repair 後由工具重新檢查每個 site 的離散選擇、固定配置、Size／BOPs、格式能力、OS+ 聯合依賴與其他硬限制。修復失敗回報明確狀態，不無限迭代。LP 的界限僅在它確實放鬆同一個合法整數問題時才有對應意義。
- Pareto 的品質軸須使用同一定義與單位的估計或實測值；不混合 BC／SQNR／ΔNLL。預估品質前緣與完整 Validation 的實測前緣分開。非支配集合只代表已探索候選中的結果，不宣稱完整全域 Pareto frontier，也不保證比 MILP 快。
- SearchReport 至少保存 backend／tool／problem／scope 版本、預算與實際消耗、status、配置 refs、約束檢查、估計分數／單位、可用 bound／gap、候選去重與未解缺漏。Backend 內的數值迭代不呼叫隱藏 LLM；只有四個註冊政策角色可產生模型決策。
- Timeout 有合法可行解時仍可作待驗證候選；無合法解時保留原 validated incumbent。任何 Backend 輸出的候選都須通過 Compiler 及固定 Validation，才能依全域規則接受。

---
