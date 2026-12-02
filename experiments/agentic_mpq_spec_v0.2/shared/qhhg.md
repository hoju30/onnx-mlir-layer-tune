# QHHG 圖建構、統計註記與驗收規格

[文件索引](../README.md) · [整體 Workflow](../workflow.md)

來源：原始 v0.2 的 §24。保留原章節編號以便追蹤；split.3（2026-11-12）更新為四 Agent 的工具與診斷分工。

QHHG 的 Node／Edge Schema、建圖演算法、Pattern Matching、統計與互動候選由本文件集中維護。

- [Profiling 工具模組](../modules/profiling.md) 執行建圖、圖查詢、Calibration Manifest 與統計蒐集；Graph Builder／Matcher 是確定性工具。
- [Evaluation Policy](../agents/evaluation.md) 解讀風險、決定追加查詢／量測、提出 Calibration 擴充需求；工具對互動候選作定量估計／實測。Search 可提出影響配置選擇的補測需求，結構風險不等於已量測 Interaction。
- 共用版本、快取與資料隔離規則見 [共用 Runtime](contracts_and_runtime.md)。

---

## 24. QHHG Construction Specification（新增：可實作的模型圖建構規格）

> **目的**：將 FP32 ONNX／ONNX-MLIR 高階圖轉成可查詢、可版本化、可掛載量化統計的 **Quantization-aware Hierarchical Heterogeneous Graph（QHHG）**。本節是設計規格與參考偽程式，不表示對應工具已完成實作。
>
>
> **資料流**：`ModelArtifact → Raw Op–Tensor Graph → Pattern/Block Hierarchy → Numerical Annotation → Risk / Interaction Candidates → ProfileReport`。
>
> **責任界線**：Graph Builder、Pattern Matcher、Calibration Manager 和統計蒐集屬 Profiling 工具模組；Evaluation Policy 根據證據選擇診斷／量測，工具執行定量測試。**不能把未量測的結構風險直接當成實際 Interaction Cost。**

### 24.1 Source of Truth、階層與建圖時機

- **主要來源（V1）**：FP32 ONNX `ModelProto` 的 `graph.node`、`graph.input`、`graph.output`、`graph.initializer`、`graph.value_info`；搭配 ONNX `shape_inference` 與 Operator Schema 查詢。
- **ONNX-MLIR（V1）**：透過 exporter／Adapter 提供與 ONNX Op／Tensor 可對應的高階資訊；若已經進入不易回溯的低階 IR，回溯失敗應標註 `MAPPING_UNKNOWN`，不可猜測 Gate／Up 身分。
- **靜態結構**：模型依賴圖，不因 Calibration 樣本改變而重建。
- **動態特徵**：Calibration Stats、Quant Error、BC／SQNR 及 Interaction Measurements 作為**可更新的 Annotation Layer**；不是把每次候選試驗都複製成一張全新結構圖。
- **V1 不處理**：無法完整解析的自訂控制流、任意 LLVM Lowering、跨未知 CustomOp 的 Pattern Matching；須有 `UNSUPPORTED_PATTERN` 或 `UNKNOWN` 明確狀態。

階層：`Model → Module/Block (Pattern) → Operator → Produced/Consumed Tensor`。`Expert` 可作 `Block` 的子類型，並附 `router_id`、`expert_index` 與路由統計。

### 24.2 Node / Edge Schema（正式型別）

**Node types：**

| Node type | 必要欄位 | 補充欄位 | 量化用途 |
|---|---|---|---|
| `OP` | `id`, `op_type`, `domain`, `opset`, `inputs`, `outputs` | `attributes`, `block_ids`, `source_ref`, `role` | 尋找量化位置、判斷等價變換合法性 |
| `TENSOR` | `id`, `value_name`, `dtype`, `shape` | `producer_id`, `consumer_ids`, `axis_semantics`, `stats_ref` | Activation 分布、Quant Error、QDQ 邊界 |
| `INITIALIZER` | `id`, `value_name`, `dtype`, `shape` | `tensor_role`, `storage_ref`, `stats_ref` | Weight/Bias 範圍、成本；不要把所有 initializer 都叫 Weight |
| `BLOCK` | `id`, `pattern_type`, `member_op_ids` | `entry_tensors`, `exit_tensors`, `parent_block_id`, `match_status` | SwiGLU／Residual／Attention／MoE 語意 |
| `MODEL` | `id`, `model_hash`, `graph_version` | `opset_imports`, `input_contract` | 版本化與整體查詢 |

**Edge types：**

| Edge type | From → To | 必要欄位／語意 |
|---|---|---|
| `PRODUCES` | `OP → TENSOR` | `output_index`；一個具名 SSA Tensor 在同一 Graph Scope 只能有一個 Producer |
| `CONSUMES` | `TENSOR/INITIALIZER → OP` | `input_index`，必須保留，例如 MatMul 的 A/B、Add 的左右 Operand |
| `BELONGS_TO` | `OP/BLOCK → BLOCK/MODEL` | `member_role`（gate/up/down、main/skip 等）；一個 OP 可同時屬於多層巢狀 Block |
| `DATA_DEPENDS_ON` | `OP → OP` | Derived edge；可按需要由 Producer/Consumer 投影，不是替代原始 Tensor edge |
| `CANDIDATE_INTERACTION` | `QuantizationSite ↔ QuantizationSite` | `risk_type`, `reason_codes`, `evidence_refs`；**僅表示待測** |
| `MEASURED_INTERACTION` | `QuantizationSite ↔ QuantizationSite` | `candidate_key_a/b`, `context_id`, `metric`, `interaction_value`, `dataset_ref`, `measurement_ref` |

實作注意：

1. 圖邊 `CONSUMES` 保留 **input index**、`PRODUCES` 保留 **output index**，不可以只保留不分方向的 Op–Op 連線。
2. `TENSOR` 與 `INITIALIZER` 必須區分：ONNX initializer 亦是具有名稱的張量，但可作獨立節點類型；其消費關係不應重複計入同一資料流。
3. 量化位置（`QuantizationSite`）是額外索引：可以指向 **Weight Tensor、Activation Tensor 或量化邊界**，不一定是 `OP` 本身。所有 BC/SQNR、Quantizer Config、Precision 候選須綁定到 `site_id`。
4. `Block` 可巢狀；不要把其中的 Operator 從原始依賴圖移除。原始圖和階層圖應並存。
5. `CANDIDATE_INTERACTION` 應在抽象的 QuantizationSite 上定義；未實測時不允許包含數值 `interaction_value`。

### 24.3 建議的資料契約與 JSON 範例

```json
{
  "schema_version": "qhhg/0.2",
  "model_id": "qwen3_0_6b",
  "model_hash": "sha256:<model-bytes-or-normalized-model-hash>",
  "graph_version": "g0003",
  "source_ir": "ONNX",
  "opsets": {"": 18},
  "nodes": [
    {"id": "op:main:gate", "kind": "OP", "op_type": "MatMul", "role": "SWIGLU_GATE", "source_ref": "onnx:main:gate"},
    {"id": "tensor:main:g", "kind": "TENSOR", "value_name": "g", "dtype": "FLOAT", "shape": ["B", "T", "D_FF"], "stats_ref": "stats://g_v1"},
    {"id": "block:swiglu_12", "kind": "BLOCK", "pattern_type": "SWIGLU", "match_status": "VERIFIED", "member_op_ids": ["op:main:gate"]}
  ],
  "edges": [
    {"type": "PRODUCES", "from": "op:main:gate", "to": "tensor:main:g", "output_index": 0},
    {"type": "BELONGS_TO", "from": "op:main:gate", "to": "block:swiglu_12", "member_role": "gate"}
  ],
  "interaction_candidates": [
    {"site_a": "site:gate_weight_12", "site_b": "site:up_weight_12", "risk_type": "NONLINEAR_BRANCH", "status": "CANDIDATE", "evidence_refs": ["pattern://swiglu_12"]}
  ],
  "annotations": {
    "profile_version": "p0005",
    "calibration_set_id": "calib_random_seed42_n50",
    "quantization_cost_version": "c0002"
  }
}
```

**約束**：上述 ID 均為示意。真正 `id` 應以 `graph_scope + source_output_name / op_signature + occurrence disambiguator` 產生，再保存 `source_mapping.json`。**不同 graph_version 的 ID 不假定相同**；改寫前後透過顯式 `lineage_map` 對應。`model_hash` 的算法（是否含 External Data）必須固定、可重現。

### 24.4 Graph Construction Pipeline（演算法）

```mermaid
flowchart TD
    A[Load ONNX Model] --> B[Checker + Opset + Shape Inference]
    B --> C[Build Scoped Tensor / Initializer Index]
    C --> D[Create OP Nodes + PRODUCES / CONSUMES Edges]
    D --> E[Validate SSA, Graph Inputs, Topology, Tensor Shapes]
    E --> F[Pattern Matcher: Residual / SwiGLU / Attention / MoE]
    F --> G[Add BLOCK Nodes and Membership]
    G --> H[Attach Calibration Statistics by Tensor ID]
    H --> I[Generate Bounded Interaction Candidate Edges]
    I --> J[Emit QHHG + source_mapping + validation_report]
```

執行步驟：

1. **Load and validate**：讀取 `ModelProto`，驗證 checker／opset；盡可能執行 shape inference。遇到 `UNKNOWN_SHAPE` 或 custom op，不得把未知維度猜成固定整數。
2. **Index values by scope**：區分 `graph.input`、`graph.value_info`、`graph.output`、`graph.initializer`；初始化所有需要的 `TENSOR` 或 `INITIALIZER` 節點。`If/Loop/Scan` 子圖需維持 scope 並另行走訪或標記 unsupported，不能直接用同名 Tensor 合併不同 scope。
3. **Create ops and edges**：按 `node.input`／`node.output` 原始順序加入 typed edges；空字串輸入（可省略的 optional input）應跳過，但保留原始 input index 的語義。
4. **Check consistency**：每個具名中間輸出唯一 producer；所有消費者要能找到 graph input、initializer 或 producer；偵測懸空參照並回報錯誤。非循環的頂層 ONNX graph 可作 topology validation。
5. **Pattern matching**：先在乾淨的 FP 模型分析高階結構，再建立 `BLOCK` 層次；允許經過合法的 `Identity`、`Cast`、`Reshape` 等 wrapper，但要有白名單及 shape 檢查。
6. **Attach statistics**：每個特徵必須有 `tensor_id`、`sample_set_id`、`transform_version`、`axis`、統計版本；不要將 FP stats 和 OS+ 之後的 stats 混成一份。
7. **Generate interaction candidates**：由明確的 Pattern／Dataflow 規則產生風險邊，**不賦予未實測的損傷分數**。在每個 Block 設上限 `max_candidates_per_block` 避免全模型 O(N²) 展開。
8. **Serialize**：輸出 `graph.json`、`source_mapping.json`、`pattern_report.json`、`graph_validation.json`；附內容 Hash 與 schema version。

#### 24.4.1 最小可實作 Python 參考（ONNX → Typed Op–Tensor Graph）

以下程式碼為**Graph Extraction Skeleton**，提供明確的 API 接點；還沒有 Pattern Matcher、Nested Graph Parser、Stats 或 Interaction Estimation。執行需安裝 `onnx`，且模型須與解析範圍相容。

```python
from __future__ import annotations
from collections import defaultdict
import onnx
from onnx import TensorProto, shape_inference, checker


def shape_of(v):
    """保留 symbolic / unknown dims；不要捏造 shape。"""
    if not v.type.HasField("tensor_type"):
        return None, None
    t = v.type.tensor_type
    dims = []
    if t.HasField("shape"):
        for d in t.shape.dim:
            dims.append(d.dim_value if d.HasField("dim_value")
                        else (d.dim_param if d.HasField("dim_param") else None))
    return TensorProto.DataType.Name(t.elem_type), dims


def extract_onnx_graph(model_path: str) -> dict:
    model = onnx.load(model_path, load_external_data=True)
    checker.check_model(model)
    try:
        model = shape_inference.infer_shapes(model, strict_mode=False)
    except Exception:
        # Production: 記錄 shape-inference warning；不要吞掉錯誤。
        pass

    graph = model.graph
    initializers = {x.name: x for x in graph.initializer}
    value_infos = {v.name: v for v in
                   list(graph.input) + list(graph.output) + list(graph.value_info)}

    nodes, edges = [], []
    value_kinds = {}
    for name, init in initializers.items():
        tid = f"init:main:{name}"
        nodes.append({"id": tid, "kind": "INITIALIZER",
                      "value_name": name,
                      "dtype": TensorProto.DataType.Name(init.data_type),
                      "shape": list(init.dims)})
        value_kinds[name] = tid

    def get_value_node(name):
        if name in value_kinds:
            return value_kinds[name]
        tid = f"tensor:main:{name}"
        info = value_infos.get(name)
        dtype, dims = shape_of(info) if info is not None else (None, None)
        nodes.append({"id": tid, "kind": "TENSOR", "value_name": name,
                      "dtype": dtype, "shape": dims})
        value_kinds[name] = tid
        return tid

    for index, op in enumerate(graph.node):
        # V1：保存原始 index 用於同一圖版本的消歧，
        # 長期映射需補 source-mapping / lineage，不能單靠 index。
        oid = f"op:main:{index}:{op.op_type}"
        nodes.append({"id": oid, "kind": "OP", "op_type": op.op_type,
                      "domain": op.domain, "name": op.name})
        for input_index, name in enumerate(op.input):
            if name:
                edges.append({"type": "CONSUMES", "from": get_value_node(name),
                              "to": oid, "input_index": input_index})
        for output_index, name in enumerate(op.output):
            if name:
                edges.append({"type": "PRODUCES", "from": oid,
                              "to": get_value_node(name),
                              "output_index": output_index})

    # Register standalone inputs/outputs and unused initializers as needed.
    for v in list(graph.input) + list(graph.output):
        get_value_node(v.name)

    return {"nodes": nodes, "edges": edges,
            "graph_inputs": [v.name for v in graph.input],
            "graph_outputs": [v.name for v in graph.output]}
```

**Skeleton 的已知限制／正式版必補**：

- 若初始化張量同時列於 `graph.input`，只建立一個節點，但記錄其雙重角色。
- 對函式子圖、`If`／`Loop`／`Scan`、模型函式 `FunctionProto` 與 CustomOp，使用 scoped parser；不允許跨 scope 名稱衝突。
- 對 `Constant` Operator 的常數輸出，保留其 Operator 與輸出 Tensor，不自動誤列為 Weight。
- Graph ID 需要處理特殊字元、排序與碰撞；正式版以結構化 UUID／hashed path 實作，不直接使用原始名稱當檔案路徑。
- 若 `shape_inference` 失敗，正式版需回傳具體 Warning 及 `shape_status`；上面 `except` 只為示意 fallback。
- 驗證唯一 producer、消費者引用與 graph topology；某些初始值也可能同時作 output。
- 上面程式碼只取得 FP graph 的基本結構，**不等於完整 QHHG**。

### 24.5 Pattern Matcher 規格（優先順序與失敗模式）

Pattern Matcher 在 Graph Builder 之後以受控規則運行，輸出 `VERIFIED / PARTIAL / AMBIGUOUS / UNSUPPORTED` 與 Evidence。

| Pattern | 必要條件 | 允許的變體 | 不應誤判的情況 |
|---|---|---|---|
| `SWIGLU` | 兩個同源 Projection；一支 Gate 經 SiLU；在 Mul 匯合；下游 Down Projection | `SiLU` 展開為 `x * Sigmoid(x)`、合法 Cast／Reshape、fused op 帶 metadata | 任意兩個 MatMul＋Mul；無法確認 SiLU 的 Mul |
| `RESIDUAL` | 分支同源或有明確 Skip Path，最後 Add 合併，且 main 分支含運算 | Identity Skip、Projection Skip／Conv1×1、Norm 在前後 | 任何普通 Add／Bias Add 都當 Residual |
| `ATTENTION` | Q/K Projection→score MatMul／Scale→Softmax→與 V 相乘 | Rotary、Transposes、Grouped Query Attention 的已知模板 | 任意 MatMul+Softmax 就視為完整 Attention |
| `MOE_ROUTER` | Router Scores＋TopK／Dispatch／Combine 與 Expert Paths 有可追蹤對應 | 已知 MoE ONNX 展開／CustomOp 對應表 | 只有 TopK，沒有 Expert 路由語意 |

**SwiGLU Matcher 參考偽程式：**

```python
def match_swiglu(graph, mul_op_id):
    if op_type(mul_op_id) != "Mul":
        return no_match()
    left, right = operand_sources(mul_op_id, expect=2)
    gate_branch = match_silu_branch(graph, left)   # SiLU op 或 g * Sigmoid(g)
    up_branch = match_linear_projection(graph, right)
    if not gate_branch or not up_branch:
        # Mul 是可交換的，亦檢查左右交換。
        gate_branch = match_silu_branch(graph, right)
        up_branch = match_linear_projection(graph, left)
    if not gate_branch or not up_branch:
        return no_match()
    if not compatible_shared_input(gate_branch, up_branch):
        return partial_or_no_match("missing_shared_input")
    downstream = match_down_projection(graph, mul_op_id)
    if downstream is None:
        return partial_match("missing_down")
    return verified_block(
        kind="SWIGLU",
        members=gate_branch.ops + up_branch.ops + [mul_op_id] + downstream.ops,
        roles={"gate": gate_branch.projection_id,
               "up": up_branch.projection_id,
               "down": downstream.projection_id},
        evidence=["shared_input", "silu_gate", "mul_merge", "down_projection"]
    )
```

`match_silu_branch` 應比對 `sigmoid(g) * g` 的兩個 operand 是否確實來自**同一個 g**，不可只檢查 op type。對輸出處的標籤 `SWIGLU_GATE/UP/DOWN` 保存 Pattern ID 與在 Graph 中的證據路徑。

### 24.6 Numerical Annotation 與 Calibration Coverage

每個 `stats_ref` 至少含：

```json
{
  "tensor_id": "tensor:main:down_input_12",
  "model_version": "sha256:...",
  "graph_version": "g0003",
  "transform_id": "NONE",
  "dataset_split": "calibration",
  "calibration_set_id": "calib_random_seed42_n50",
  "sample_count": 50,
  "token_count": 4096,
  "axis": -1,
  "statistics": {
    "min": -8.2, "max": 11.3, "mean": 0.08, "variance": 1.2,
    "abs_p99": 5.1, "outlier_ratio": 0.007,
    "per_channel_stats_ref": "stats://down12_channels"
  },
  "statistics_definition": {
    "outlier_condition": "abs(x) > k * channel_robust_scale",
    "k": 6.0,
    "robust_scale_definition": "explicitly versioned implementation"
  },
  "validity": {"status": "VALID", "nan_count": 0, "inf_count": 0}
}
```

- 以上數字為**示意**，`outlier_ratio` 必須保存閾值定義，否則無法跨實驗比較。
- Calibration Manifest 由 Profiling 工具模組的 Calibration Manager 管理；Evaluation Policy 提出取樣／覆蓋與擴充建議，Coordinator 提資源配置、Budget Manager 核准後由工具抽樣與版本化。Streaming stats 的 Token-wise、Channel-wise 與 Expert-specific 統計維度須明確保存。
- 對 MoE 記錄 `expert_id`、`route_mode`（`FIXED`／`DYNAMIC`）、有效 Token Count 與 Selection Frequency；樣本不夠時標記 `LOW_COVERAGE`，不可把「缺少數據」當成「低敏感度」。
- 若自訂 Posit 模擬器只在某些 Tensor 可用，Quant Error 註記 `UNSUPPORTED`，不補造數值。

### 24.7 Interaction Candidate Generation（不等於量測）

生成策略：

1. `W_A_COUPLING`：在同一 Conv／MatMul 的 Weight 與 Activation 量化位置間建立 candidate。
2. `NONLINEAR_BRANCH`：`SWIGLU` block 中 Gate↔Up 量化位置，以及 Down Input 的 propagation risk。
3. `BRANCH_MERGE`：Residual 兩側量化位置。
4. `ATTENTION_COUPLING`：Q↔K，Score↔V 等明確依賴邊界。
5. `CROSS_LAYER`：有資料依賴的相鄰或特定深度內 Op，配合明確的 depth cap。
6. `ROUTING_DEPENDENCY`：Router↔Expert，以及 Router Input 的上游依賴。
7. `TRANSFORM_QUANT_COUPLING`：以受控候選配置 ID 描述 OS+ × Format，避免視作模型真實 Data Flow Edge。

**候選優先權**可由結構證據強度、Calibration Coverage、先前 Prediction Mismatch、數值異常程度及測量成本組合形成，但 V1 不建議直接形成未經驗證的「真實損傷」分數。輸出：

```json
{
  "candidate_pair_id": "pair:gate12-up12",
  "site_a": "site:gate_weight_12",
  "site_b": "site:up_weight_12",
  "risk_type": "NONLINEAR_BRANCH",
  "status": "UNMEASURED",
  "reason_codes": ["SWIGLU_PATTERN", "SHARED_MUL"],
  "evidence_refs": ["pattern://swiglu_12"],
  "suggested_methods": ["SELECTIVE_PAIRWISE", "BLOCK_EVAL"],
  "estimated_eval_cost": {"forward_passes": 3},
  "priority_status": "PROPOSED"
}
```

其中 `estimated_eval_cost` 為**由實際工具成本模型提供的估計**；範例的 `3` 只表示尚需評估其三種配置，若已有 cached single-node 結果或要做完整 NLL，成本會不同。尚未量測時不得出現 `interaction_value`。

### 24.8 更新與版本追蹤（Graph／Stats／Interaction）

| 變更 | 需處理的項目 | 可以重用的項目 |
|---|---|---|
| Calibration Sample／Seed 改變 | 新 `stats_version`、Quant Error、Cost、Coverage | 原始 Op–Tensor 結構及已確認 Pattern |
| Per-tensor → Per-channel | Quantization config／Error／Cost | FP32 Graph、FP32 基本統計（若粒度足夠） |
| INT4 → Posit4 | Quantization candidate／Cost／Pairwise context | Graph 與原始 FP32 Dataset Metadata |
| NONE → OS+ | 受影響的 Tensor Stats、Weight、Cost、Graph Rewrite Lineage | 未受影響的上游原始輸入及其 stats（經檢查） |
| QDQ 插入 | `quantized_graph_version`、Mapping、量化邊界 | 原始 Semantic Graph 保留獨立版本 |
| Runtime Pass 改變 | Compiler Run Artifact、可能的 Mapping | 若數值／語義不變，可重用 FP Graph Features |
| 上游配置改變 | Conditional Stats、Pairwise/Cost Context | 不依賴 Context 的純結構資料 |

快取判定以 `model_hash, source_graph_hash, transform_hash, calibration_set_id, candidate_config_hash, context_id, stats_version, tool_version` 為基礎。**不能只因 Node ID 一樣就相信此前 Cost 還有效。**

### 24.9 Graph Tool APIs 與查詢契約

```python
from __future__ import annotations

# API proposals; return types represent proposed dataclasses / schemas.
def build_qhhg(model_ref: str, ir_level: str = "onnx") -> GraphArtifact: ...
def validate_qhhg(graph_ref: str) -> GraphValidationReport: ...
def match_patterns(
    graph_ref: str,
    patterns: tuple[str, ...] = ("RESIDUAL", "SWIGLU", "ATTENTION", "MOE")
) -> PatternReport: ...
def attach_calibration_stats(graph_ref: str, calibration_manifest_ref: str) -> ProfileArtifact: ...
def find_upstream(graph_ref: str, site_id: str, max_depth: int = 4) -> SubgraphArtifact: ...
def get_block_context(graph_ref: str, site_id: str) -> BlockContextReport: ...
def list_interaction_candidates(
    graph_ref: str, pattern_type: str | None = None, limit: int = 100
) -> InteractionCandidateList: ...
def resolve_site_to_onnx(graph_ref: str, site_id: str) -> SourceMappingReport: ...
```

每次 API 回應須包含 `status`（`SUCCESS/PARTIAL/UNSUPPORTED/ERROR`）、`graph_version`、`source_refs`、`warnings`、`artifact_ref`。大型圖應回傳**索引與統計摘要**，不要把完整權重或原始 Activation Dump 直接放進 LLM Context。

### 24.10 QHHG Unit／Integration Tests（Definition of Done）

| 測試 ID | 輸入 | 必須檢查的結果 |
|---|---|---|
| `G01` | 單層 MatMul＋Bias Add | 正確區分 MatMul 2 個 operand、Initializer、Bias Add；不錯判成 Residual |
| `G02` | Conv＋Residual Add | 辨識 Main/Skip Branch 與 Shared Source；建立 verified residual Block |
| `G03` | Gate→SiLU、Up、Mul、Down | 辨識 Gate／Up／Down 角色；只有符合 Pattern 才標成 `VERIFIED` |
| `G04` | `g*Sigmoid(g)` 形式 SiLU | 仍能辨識 SwiGLU；普通 Mul 不應誤判 |
| `G05` | Q/K Softmax Attention（簡化圖） | 能保留 Score MatMul、Softmax、V 路徑；無法辨識時 `PARTIAL` |
| `G06` | MoE TopK／Expert dispatch | 在已支援 Template 可辨識；未知 CustomOp 回 `UNSUPPORTED` |
| `G07` | 相同 FP Graph、不同 Calibration Seed | 結構 hash 相同、Stats 版本不同、需更新 cost refs |
| `G08` | 套用 OS+／QDQ | Graph Rewrite 前後保存 lineage、受影響 stats invalidated |
| `G09` | 故意缺 Producer／重複輸出 | Validation Failed，具體列出位置，不產生有效 `VERIFIED` Graph |
| `G10` | Gate／Up 只有結構關係 | 產生 `CANDIDATE_INTERACTION`，不產生虛假的 Interaction Cost |
| `G11` | symbolic dims／unknown shape | Shape 可為 symbolic/unknown，不創造固定維度 |
| `G12` | 子圖／CustomOp | 不跨 scope 誤接同名 Tensor，未知 Pattern 明確標示 |

**QHHG V1 驗收標準**：`G01–G04, G07–G11` 必過；`G05, G06, G12` 依當前支援模板定義 `SUPPORTED` 或 `UNSUPPORTED`，不能假成功。所有 Verified Block 應能透過 `source_mapping` 回連 ONNX 原圖；缺失部分列入 Coverage Report。

---
