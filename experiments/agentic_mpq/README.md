# Agentic MPQ：ONNX-MLIR 混合精度量化研究

本目錄位於 `onnx-mlir-layer-tune/experiments/agentic_mpq/`，實作規格在相鄰的 [agentic_mpq_spec_v0.2](../agentic_mpq_spec_v0.2/README.md)，數值與編譯工具重用 [mixed_precision](../mixed_precision/)。目前有 ResNet18、Qwen3-0.6B 與 OLMoE-1B-7B 的工具與 rule-policy 驗證；目前狀態見 [IMPLEMENTATION_STATUS.md](../agentic_mpq_spec_v0.2/IMPLEMENTATION_STATUS.md)。

四角色共用模型從 Backend YAML 讀取，目前指定 `anthropic/claude-sonnet-5.5`（OpenRouter 上的 claude-sonnet-5-5）；非空 `OPENROUTER_MODEL` 依原規格優先，最終值和來源寫入 manifest。

2026-11-14 已將程式、規格、contexts 與 runs 搬入編譯器專案；原工作區的同名目錄保留為相容性 symlink，讓歷史紀錄中的絕對路徑與 native constants 仍可解析。請從本目錄執行下列命令；搬移範圍與驗證見 [目錄遷移紀錄](../agentic_mpq_spec_v0.2/reports/repository_relocation_20261114.md)。

目前可以執行離線四角色整合流程、建立基礎 QHHG、求解明確的加性成本問題，以及規劃／隔離執行舊 native baseline。**Demo 的候選成本、編譯檢查與品質數字都是 synthetic fixture，不能作為量化研究結果。** HiGHS 是實際求解器；demo 中使用的成本表仍是合成資料。

## 執行

從此目錄執行，不必安裝套件：

```bash
PYTHONPATH=src python3 -m agentic_mpq inspect-config
PYTHONPATH=src python3 -m agentic_mpq demo --output runs/synthetic_reference
```

已有的 HTQ 虛擬環境含 NumPy／SciPy，可用真實 HiGHS 跑相同小型案例：

```bash
PYTHONPATH=src ../../../HTQ/.venv/bin/python -m agentic_mpq demo \
  --solver MILP_HIGHS --output runs/synthetic_highs
```

輸出包含 `run_manifest.json`、`graph.json`、`state.json`、`agent_trace.jsonl`、`best_config.json`、`evaluation_report.json` 與 content-addressed `artifacts/`。相同 run 目錄禁止直接重跑覆寫；Runtime Python API 提供 `resume`。執行中斷而尚待確認的工具會阻止恢復，避免重做副作用。

Demo 執行的路徑是：Coordinator 委派量化候選 → Search 求解 → Search 申請 Evaluation 補測 → Search 根據補測結果再次求解 → 各配置經 fixture 編譯／完整驗證 → Coordinator 接受改善並停止。局部 `RETURN` 不會停止全域 Run，`ACCEPT` 後仍可繼續。

## 模型圖與搜尋

```bash
PYTHONPATH=src python3 -m agentic_mpq graph model.onnx --output runs/profile/graph.json
PYTHONPATH=src ../../../HTQ/.venv/bin/python -m agentic_mpq solve problem.json --output runs/search.json
```

`graph` 也接受 ONNX-like JSON 描述，格式與 `demo.demo_model()` 相同。真實 `.onnx` 載入需要 optional `onnx` 套件，目前檢查過的 Python 環境未具備它。外部權重未由 graph loader 載入或計入 protobuf hash，數值快取還需要額外權重 provenance。

`solve` 的 JSON 結構見 `tools.py` 模組說明。`MILP_HIGHS` 需要 NumPy／SciPy；`EXHAUSTIVE_REFERENCE` 僅處理受 `max_combinations` 限制的小問題，不會假裝為 MILP。成本單位／Context 混用、未知成本、未實作的交互項與違反硬限制的配置會被拒絕。

## 舊 baseline 接點

下列命令只產生計畫，不執行模型：

```bash
PYTHONPATH=src python3 -m agentic_mpq baseline-plan \
  --model resnet18 --run-dir runs/legacy_resnet18 --timeout-seconds 600
```

明確使用 `baseline-run` 才會啟動既有 `run_native_auto.py`；可用 `--python`、`--repo`、`--images-dir` 指定原實驗環境。數值設定與環境仍需先按實際資源確認。Adapter 使用獨立 cwd／子行程環境與有限 timeout，保存 log、計畫和結果；非空輸出目錄不能覆寫。

此接點保留舊 activation 的 signed-affine、static、min/max 語義，weight 依原管線採 per-channel。它不是新 symmetric activation 路徑。既有完整評估可能綁定 held-out test，因此結果明確標為不可供 Agent 選擇；新的 validation adapter 與 symmetric 建表／推論仍待接通。

## 實作範圍

- `graph.py`：Op／Tensor／Initializer、source mapping、穩定 scoped ID、Residual／SwiGLU 的有限 Pattern、版本化統計 annotation；不把結構風險當作實測交互成本。
- `tools.py`：配置限制檢查、加性 MILP／小型枚舉，以及隔離的 frozen legacy adapter。
- `contracts.py`、`config.py`：已實作動作子集的驗證、有限預算與資料 split 檢查；不是整份規格 YAML 的完整 loader。
- `runtime.py`、`storage.py`：序列化的分層任務、父子 Grant、角色／scope／版本檢查、工具白名單、失敗及 replay、完整驗證後接受候選、原子 JSON snapshot。
- `backend.py`：Scripted Mock 與 OpenRouter transport adapter。離線測試涵蓋單一 `submit_action`、任務訊息歷史、有限重試、用量不明與模型／Provider 檢查。
- `context.py`、`context_bench.py`：LLM 輸入大小控制（agentic-mpq-context/1）與離線 benchmark，見下方「LLM 輸入大小」一節。

OpenRouter adapter 預設禁止連線；真實使用必須有明確允許、完整設定、匹配的能力探測證據，以及每次 API 呼叫前後的預算授權／結算 callback（`live.LLMLedger`）。

## Live API（需要 `OPENROUTER_API_KEY`，會產生費用）

設定在 [configs/openrouter_live.yaml](configs/openrouter_live.yaml)：模型 `anthropic/claude-sonnet-5.5`、只用 `anthropic` provider、`tool_choice: auto`、reasoning effort `low`、每次最多 4096 輸出 token、總上限 1M token／3 美元。執行前請先確認這些值。

```bash
export OPENROUTER_API_KEY=...
# 1. 能力探測（約幾美分），寫出 probe.json。預設 BOUNDED：三輪，第三輪在歷史整理之後
PYTHONPATH=src python3 -m agentic_mpq probe --output runs/probe_YYYYMMDD --allow-live
# 2. 探測通過後，讓真實模型做四角色合成 demo 的每個決策（預設 COMPACT＋BOUNDED）
PYTHONPATH=src python3 -m agentic_mpq live-demo --probe runs/probe_YYYYMMDD/probe.json \
  --output runs/live_demo_YYYYMMDD --allow-live
```

- 兩個指令都必須加 `--allow-live`，輸出目錄必須是新的。
- run 的歷史模式必須是 probe 涵蓋過的：BOUNDED run 需要 BOUNDED probe。舊的兩輪 probe（`--history-mode APPEND_ONLY`）只能用於 `--context-mode FULL`，或 `--history-mode APPEND_ONLY` 的 run。
- 每次請求先在 `llm_ledger.jsonl` 預留上限再送出，回應後結算；結束時寫 `llm_usage.json`。紀錄只有 metadata 和用量，沒有訊息內容或金鑰。
- `live-demo` 仍使用合成工具與成本表：它測的是 Agent 迴圈與 API 協定，不是量化結果。照劇本長度約 22 次請求、估計 0.6 美元；由模型決策時步數可能較多。

## LLM 輸入大小（agentic-mpq-context/1）

規格見 [../agentic_mpq_spec_v0.2/shared/context_budget.md](../agentic_mpq_spec_v0.2/shared/context_budget.md)。只縮減送進 LLM 的內容；工具與 solver 一律讀完整資料。

- **模式**
  - `--context-mode COMPACT`（CLI 預設）：observation 只列索引頁與摘要（附 total_count／has_more／next_cursor），site 清單改為 `target_scope` 引用。
  - `--history-mode BOUNDED`（COMPACT 的預設）：request 只帶角色規則、程式產生的工作紀錄、近期回合與最新 observation。
  - `--context-mode FULL`：舊的 observation 與 append-only 歷史，作為對照。沒有 `context` 設定的 run（含既有 run 與 resume）都是 FULL。
  - 預設上限：request 96,000 字元、observation 36,000、工具回覆 12,000、保留 6 個回合、索引每頁 16 筆、查詢每頁最多 64 筆。這些只是工程起點，不是模型的 context window。
- **READ_CONTEXT**：所有角色都有，讀取 cost_tables／candidate_pools／candidates／evidence_index／task_results／targets／task_failures 的索引或單一物件，可用 sites／fields／cursor／limit。每次占一步，不扣工具預算。null 表示未知（不是 0）；缺列或缺選項另外標示；沒要求的欄位不展開。回覆整體（含封裝）不超過工具回覆上限。
- **READ_EVIDENCE**：以完整回覆（內容加來源與封裝）檢查上限，超過就回 `EVIDENCE_TOO_LARGE` 並提示可放入的列數與 READ_CONTEXT 分頁方式。成功的 READ_CONTEXT／READ_EVIDENCE 回覆不會再被縮成只剩引用。
- **失敗紀錄（task_failures）**：COMPACT observation 一律列出目前 task 被拒的動作（依「相同請求＋錯誤」合併，OPEN 在前，最多 8 筆），含動作、targets、純量參數、錯誤碼與訊息、次數、版本是否仍為目前版本，以及之後是否有相同請求成功（RESOLVED）。其餘用 READ_CONTEXT `task_failures` 分頁讀取，帶 id 可讀完整訊息、每次發生與當時送出的提案。這份清單由 Runtime 事件產生，不受歷史整理影響，resume 後相同。
- **`target_scope_ref`**：ActionProposal 的選填欄位，搭配 `targets: []` 使用，表示目前 task 的全部 targets。Runtime 會先展開成明確清單再驗證、執行。值是 `""` 或 null 時視同沒填，使用明確的 targets。
- **超出上限**：最小合法 request 仍放不下時（APPEND_ONLY 則是完整歷史超過 request 上限時），回 `CONTEXT_BUDGET_EXCEEDED`，不送出也不計費。子任務以 Runtime 報告結案，根任務停止。FULL 沒有上限。
- **紀錄**：每次 request 的大小與分區塊統計寫在 ledger 的 `context_size`；BOUNDED 歷史存在 run 目錄的 `llm_histories.json` 與 Artifact Store，resume 時還原。
- **Resume**：新的 action ID 接在已提交的 ID 之後，不會重用。模型回覆一被接受，就連同提案存進歷史；若中斷時 Runtime 已提交但結果還沒記錄，resume 時以原 ID replay 補上結果（不扣步數）；若提案還沒執行，resume 時執行一次。

離線 benchmark：合成的 dense（196 site）與 MoE（3072 site）fixture，由 RulePolicy 透過假 transport 跑完整個 backend，不呼叫模型或 API，約 1 分鐘。

```bash
PYTHONPATH=src ../../venv/bin/python -m agentic_mpq context-bench --output runs/context_bench_YYYYMMDD
```

## 真實 CNN 工具（ResNet18）

設定沿用 CNN 基線比較（`onnx-mlir-layer-tune/experiments/mixed_precision/run_cnn_baselines.py`），所以 Agent 的結果可以和 BC／SQNR／HTQ／HAWQ 在相同 caps 下比較：

- site：所有 Conv／Gemm 權重，第一層 conv 和分類器固定 INT8；
- 權重：對稱、per-output-channel INT（提供 int4～int8）；
- activation：每個權重節點的輸入／輸出都是 INT8 per-tensor。預設是 affine、沿用基線的固定 range（舊的量化器）。Quantization Policy 可以改用 symmetric，以及在 calibration 上重新校正 range（MINMAX／PERCENTILE／MSE／KL）；
- 權重 rounding 預設四捨五入，也可選 STOCHASTIC 或 ADAROUND；另外可以對 conv 輸入做 OS+ 轉換（會產生新的模型版本）；
- 資源：權重 bytes 和 BOPs（MACs × 權重位元 × activation 位元）；
- 資料：
  - calibration 分兩個子集：`pool` 是基線 calibration pool 的前 64 張（10 類，給 BC／SQNR）；`wide` 是從本機已有的 train shard 隨機抽的 1024 張（202 類，給 range、AdaRound、OS+）；
  - 基線那個從沒用過的 ImageNet val shard（3572 張）用固定 seed 切成 Agent 選配置用的 validation（1000 張）和 held-out test（2572 張）。

指令需要 onnx-mlir venv（onnx、onnxruntime、SciPy）：

```bash
PY=../../venv/bin/python
# 1. 一次性：資料切分（含 wide calibration）、site、activation range、QHHG 圖，以及隱藏的基線參考值（約 25 秒）
PYTHONPATH=src $PY -m agentic_mpq prepare-cnn-context --output contexts/resnet18_20261113b
# 2. run：rule 是不用 LLM 的規則式 policy；live 由真實模型決策（需 probe 和 --allow-live）；--variant 選變體
PYTHONPATH=src $PY -m agentic_mpq cnn-run --context contexts/resnet18_20261113b --policy rule \
  --point knee --output runs/cnn_rule_YYYYMMDD
PYTHONPATH=src $PY -m agentic_mpq cnn-run --context contexts/resnet18_20261113b --policy live \
  --probe runs/probe_YYYYMMDD/probe.json --point knee --output runs/cnn_live_YYYYMMDD --allow-live
# 3. run 結束後才可執行，而且只能一次：incumbent 在 held-out test 上的結果，旁邊附基線參考
PYTHONPATH=src $PY -m agentic_mpq evaluate-test --context contexts/resnet18_20261113b --run runs/cnn_rule_YYYYMMDD
```

| 角色 | 動作 | 內容 |
|---|---|---|
| Quantization Policy | `PROPOSE_CANDIDATE` | 登錄候選池，可選擇：權重格式（int4～int8，或原生 posit runtime 的任一 p<N>e<ES>：4–7、9 bits 有 ES 0–3，8、10–16、32 bits 有 ES 0–2，共 47 種；同位數不同 ES 是不同候選）；activation 格式（int4／int6／int8 或同一組 posit，候選變成「權重×activation」）；權重 per-channel 或 per-tensor；activation 量化器（affine 或 symmetric，range 用基線固定值，或以 MINMAX／PERCENTILE／MSE／KL 重新校正）。權重四捨五入 |
| Quantization Policy | `QUANTIZE_CANDIDATE` | 同上，但權重 rounding 用 STOCHASTIC（有 seed）或 ADAROUND（GPU 逐層，6 bit 以下；int4＋int6 約 4–7 分鐘）；per-channel 和 per-tensor INT 都支援，posit 權重不支援。**CNN 0.40 起不提供**（見下一列）；LM、CNN `--prompt-profile 0.39` 仍有 |
| Quantization Policy（CNN，0.40） | `PROPOSE_CANDIDATE`（單一建池入口） | 上面兩個工具合併：`rounding` NEAREST／STOCHASTIC／ADAROUND 都由它建。`base_pool_id`：以某個已登錄的池為基準，只改這次給的參數（activation 依鍵合併；換 range_method 會丟掉舊的 percentile，改回 BASELINE_FIXED 會丟掉 calibration_samples；rounding 用到的 seed／calibration_samples 沿用）。結果列出 `derived_from`、`changed`（from → to）、`reused`（仍有效的 activation range／rounded weights，依設定是否相同判斷）、`recomputed`（附原因；ADAROUND 依每層輸入的 INT8 range 擬合，所以 range 一變就重跑）。預留秒數依計畫：重跑 ADAROUND 每格式 210 秒、STOCHASTIC 或校準 60 秒、全部沿用 5 秒。`changes_vs` 對照宣告的基準池（`against_is: base_pool_id`），run_facts 的池附 `base_pool_id` |
| Quantization Policy（CNN，0.41） | `activation.overrides`（PROPOSE_CANDIDATE） | 最多 4 條、依序套用：`{"sites": [...] 或 "name_prefix": "layer3", "tensor": input/output/both, "range_method", "percentile"}`，指定一組 site 的輸入／輸出 tensor 用哪種 range 方法，其餘 tensor 用池的 range_method；有 `base_pool_id` 時，方法、對稱、校準張數都沒變的 tensor 直接沿用基準池的值。被多個 site 共用的 tensor（如 block 輸入同時給 conv1 與 downsample）只有一個 range，結果的 `also_sets_tensors_of` 會列出也被改到的 site。每個池只有一份 range 檔（`ranges_layered.json`），校準、預覽、成本表、AdaRound 與編譯都讀它。ADAROUND 只重擬合輸入 range 有變的 site，其他 site 的 rounded weights 照抄基準池；只改輸出 tensor 時 AdaRound 整份沿用。逐層 W/A 位元仍由 MILP 分配。run_facts 多一個設定 `activation_range_overrides`（預設 []）。`--prompt-profile 0.40` 不提供 overrides |
| Quantization Policy | `PREVIEW_POOL` | 預覽一個候選池：它的 SQNR 成本表（calibration pool 10 張，已登錄就沿用）加一次資源上限下的 MILP，回傳最佳配置的預測損傷（logit 平方誤差，越小越好）。不同量化器的候選池單位相同、可以直接比較；表會登錄，不登錄候選 |
| Quantization Policy | `OS_PLUS` | 對指定 conv 的輸入逐 channel 選「不改／shift／scale／兩者」，目標函數的權重格式可指定；折進 conv 並檢查 FP32 等價，產生新的模型版本。`NONE` 回到原模型 |
| Search | `SOLVE_MILP` | HiGHS 精確求解，可排除已找到的配置；成本表帶交互項時一併放進 MILP |
| Search | `RUN_SEARCH_BACKEND` | 改用 LP 鬆弛＋修復（附下界和 gap）或 Pareto beam；兩者是啟發式，只保證可行 |
| Search | `PROPOSE_VALIDATION_CANDIDATES` | 一次提出 k 個（≤5）彼此至少差 d 個 site 的配置，按 k 次求解計費 |
| Search | `SELECT_CANDIDATE_POOL`、`SELECT_SEARCH_SCOPE` | 移除部分候選；或局部搜尋（範圍外的 site 固定為某個候選的選擇） |
| Search | `SELECT_INTERACTION_SCOPE` | 選擇 MILP 要用哪些已量測的交互項 |
| Evaluation | `DIAGNOSE_RISK` | 參數／MAC 占比、per-channel outlier、各格式的相對權重誤差、activation range、residual block；可加 activation 統計（各 channel 最大值分佈、零的比例） |
| Evaluation | `USE_BC`、`USE_SQNR`、`USE_OUTPUT_KL`、`USE_RECON_MSE`、`USE_HAWQ` | 成本表。calibration 用 pool（10／32／64 張）或 wide（64／128／256 張）。BC 在候選池有 activation 選擇時算 B＋C（原生流程、用候選池的 range），是唯一能為 p8e1 activation 估價的；模擬類 estimator 只能處理 int activation；HAWQ 只算權重，限 per-channel INT、A8 |
| Evaluation | `ESTIMATE_PAIR` | 在 SQNR 表上加量測的成對交互項（同時量化兩個 site 的雜訊減去兩者各自的雜訊） |
| Evaluation | `REFRESH_SENSITIVITY`、`CONDITIONAL_EVAL` | 條件 SQNR：其他 site 照某個候選量化時，此 site 額外增加的雜訊（前者產生成本表，後者只量少數 site） |
| Evaluation | `ESTIMATE_BLOCK` | residual block 輸出的誤差與非加成性 |
| Evaluation | `FULL_EVAL` | 已編譯的候選在 validation 上的 top-1／top-5／loss |
| Coordinator | `REQUEST_COMPILE` | onnx-mlir native 編譯，並用 2 張 calibration 圖檢查輸出是否有限 |
| Coordinator | `REQUEST_ESTIMATE`、`REQUEST_PAIRWISE`、`REQUEST_REFRESH`、`PROFILE_MORE`、`EXTEND_CALIBRATION`、`REQUEST_FULL_EVAL` | 委派給 Evaluation 的子任務，名稱表明用途 |

**預算**（`budgets.resources`）：
- `tool_calls`、`backend_calls`、`full_evaluations`：計次。
- `llm_micro_usd`：LLM 費用，每次請求先從發出請求的任務額度預留上限，再依回報費用結算。
- `tool_seconds`：工具實測秒數，每次呼叫先預留時間上限估計，再依實測結算；設定裡沒有這項時只記錄、不限制。
- 子任務的各項額度都由委派時的 `requested_budget` 切出，沒用完的退回；子任務的 LLM 額度用完時，只結束該子任務。例外是子任務的前 3 次請求（一個動作、依結果再做一次、RETURN）：額度不夠這次預留時，Runtime 從上層任務剩下的 LLM 額度補足差額，上層也不夠才結束（每次記成 `LLM_GRANT_TOP_UP` 事件，含 `request_number`；報告列出累計的 `llm_top_up_micro_usd`）。後面的 prompt 會變長、可能跨到較貴的級距，所以逐次補，而不是只按第一次的大小估。第 4 次起不補。
- 每次 LLM 請求先預留上限：估計的 prompt token（字元數 ÷ 2 + 2,000）× 輸入單價 + 輸出上限 × 輸出單價，再乘 1.5。`pricing.tiers` 可列出依 prompt 大小計價的級距（`min_prompt_tokens` 由小到大、單價不能比下一級低），預留時用估計 prompt 所在的級距；估計值本來就偏高；實際用量（token 或費用）超過預留上限時，後端會停下對帳。

**子任務交接**（agentic-mpq-task/1，規格見 `agentic_mpq_spec_v0.2/shared/task_handoff.md`）：
- 委派的 `arguments` 是 `{"task_request": {objective, input_refs, expected_outputs, version_policy}, "max_local_steps"?}`。交付條件（pool／cost_table／candidate／validation／evidence／model）由 Runtime 依成果來源與目前版本檢查。
- `RETURN` 帶結構化回報：`completion_status`、`output_refs`、`decision_summary`、`unresolved_items`、`suggested_next_action`、`schema_version`。宣稱與檢查不符時拒絕，任務保持開啟。
- 步數或 LLM 預算耗盡、全域停止時，由 Runtime 用同一套檢查寫報告，不呼叫 LLM。
- 父任務在 `child_task_results` 和 evidence_index 的 `task_result:<id>` 讀取子任務的報告。
- 委派說明列出接收角色每個工具的成本；有 tool_seconds 預算時，成本含該工具執行時預留的秒數（例如 FULL_EVAL 300 秒）。子任務的額度蓋得住工具的整份成本，才看得到那個工具。委派的 `requested_budget` 若連一個能產出必要成果的工具都付不起，當場以 `BUDGET_INSUFFICIENT` 拒絕，訊息列出各工具需要多少。
- 子任務的 observation 附 `return_example`：依目前完成檢查、Runtime 會寫出的 RETURN arguments，可以照送或改寫摘要。
- 成果種類 `preview`：每次 PREVIEW_POOL 成功就以量化器 id 登錄一份預覽（同一量化器只算一份）。TUNE_QUANTIZER 可以要求 `preview` ×k，Runtime 檢查子任務是否真的比較了 k 種量化器；有 PREVIEW_POOL 時，委派範例就要求 1 個候選池＋2 份預覽。各池的預覽值顯示在候選池清單，之後的委派範例改用預覽最低的池。
- observation 的 `objective.reference`：實驗知道時，附上未量化（FP32）模型在同一個 validation 上的品質。ResNet18 用 context 目錄的 `fp32_validation.json`（onnxruntime FP32，top-1 0.733、loss 1.175）；檔案的 split 或模型雜湊不符時拒絕。
- 委派範例（`delegation_examples`）只示範格式：`arguments` 帶這次 run 的 id，但 objective 是佔位、expected_outputs 是空的，協調者要根據證據自己寫目標（要子任務試什麼、為什麼），並從 `output_templates`（該動作每種成果一份合法模板）挑需要的成果和數量；原樣送出會被拒並說明。`requested_budget` 足夠子任務對範例的主要成果跑一次任一產出工具（含預留秒數）再多一次呼叫，以協調者剩餘額度為上限（TUNE_QUANTIZER 在有 PREVIEW_POOL 時另含比較 3 個量化器的額度）。
- 工具的預留秒數可依參數而定：QUANTIZE_CANDIDATE 用 STOCHASTIC 預留 60 秒，ADAROUND 依 ≤6-bit INT 格式數每種 210 秒（最多 630 秒）；剩 60 秒以上就提供這個工具，實際呼叫時秒數不夠會以 `BUDGET_EXCEEDED` 拒絕並說明需要多少。
- 預算不足的拒絕（委派、追加、工具扣款、預留）列出每項不夠的資源：「backend_calls requested 5, remaining 4」；夠的資源不列。
- 委派的 targets 讓要求的成果不可能產出時，當場以 `INVALID_TARGET` 拒絕，不分出預算：要候選配置的委派必須涵蓋全部 allocation site（候選配置會分配每個 site）；要池、成本表或模型的委派不能是空的。訊息會說明 `targets []` 必須搭配 `target_scope_ref` 才代表整個範圍。
- `evidence_refs` 可以填 evidence_index 的名稱，Runtime 換成該項的 ref；不是已存成果的值會被拒絕，訊息說明可填什麼。
- 開啟 `auto_preview_pools` 時，PROPOSE_CANDIDATE／QUANTIZE_CANDIDATE 也算是 `preview` 成果的產出工具（建池時由 Runtime 預覽，先扣整體預算），所以要求預覽的 TUNE_QUANTIZER 不必分 backend 呼叫給子任務。
- 後端設定 `retry_policy.retry_transport_failures`（預設 false）：設為 true 時，傳輸失敗（沒有回應，例如逾時）會在 `request.max_attempts` 內等 `backoff_seconds × 次數` 後重送；失敗那次的用量標為 PENDING_RECONCILIATION，仍以預留上限計費。
- `run_facts`（實驗設定，CNN 預設開）：協調者（根任務）的 observation 附 Runtime 算出的事實：各條路徑（新池用 PROPOSE_CANDIDATE／QUANTIZE_CANDIDATE、在現有池再找一個配置）需要多少工具資源和步數、現在付不付得起、差多少；每個池的量化器設定（rounding、權重粒度、activation 對稱與 range、模型轉換、權重／activation 格式）、預覽與量測結果；每個設定的預設值、用過的值和還沒有任何池用過的值（只列已登錄工具提供的；「沒試過」不是建議）；已驗證候選相對 incumbent 的配對增益與標準誤數。只給事實，不給指令。
- `preview_reference`：context 目錄有 `default_preview.json` 時，實驗設定附上預設量化器（PROPOSE_CANDIDATE 不帶參數）在該資源點的預覽值，顯示在 `run_facts.preview_reference`，作為每個池預覽值的比較尺度。不建池，所以協調者仍要自己選第一個量化器。檔案必須和 context 的模型、calibration、ranges、預設格式及該點的上限一致，否則拒絕。ResNet18 knee 的值是每張 542.17，取自 Runtime 先前的預覽。
- 預覽的設定比較（需要 `run_facts`）：每次預覽登錄時，Runtime 把這個池和它之前預覽最好的池（目前模型版本；沒有時用 `preview_reference` 的預設量化器）比較，結果附 `changes_vs`：比較對象、雙方的預覽值、改了哪些量化器設定（from／to）。一次改了多個設定時加註：單一池的預覽分不出是哪個改動造成差異；只改一個時註明差異就是那個設定的效果。run_facts 的每個池也列出 `changes_vs`（對象與設定名稱）。Quantization Policy 的角色說明和協調者的 TUNE_QUANTIZER 說明都加了一句原則：從預覽最好的池出發，一次只改一個設定。
- 若某個設定只能由特定工具設定（例如 ADAROUND／STOCHASTIC 需要 QUANTIZE_CANDIDATE），而新池把它改回預設值，`changes_vs` 的附註會說明：要保留這個設定，池必須由那個工具建立。（0.39 以前；CNN 0.40 只有一個建池入口，用 `base_pool_id` 保留其他設定，這個附註不再出現。）
- 模型轉換（OS_PLUS）只在 `version_policy: ALLOW_MODEL_TRANSFORM` 的 TUNE_QUANTIZER 子任務裡提供；PINNED（委派範例的值）任務中不出現在 allowed_actions，硬送會在執行、扣款前以 `VERSION_PINNED` 拒絕，訊息說明要用 ALLOW_MODEL_TRANSFORM。run_facts 的 `settings.model_transform.requires`，以及 STOP_REVIEW／SEARCH_REVIEW 列出沒試過的轉換時，都附上這個委派需求。
- 每次 run 的經驗只留在該 run（2026-11-27）：工具說明只寫定義、機制與成本，不寫在評估模型上實測得到的結論（拿掉 LM OS+ 的 +0.0185、LM／CNN HAWQ 的實測穩定度與相關性）。LM 的 `USE_BC` 改用固定扣款（`Tool.nominal_seconds`）：2／4／10 個 window 各扣 540／660／1080 tool_seconds（照沒有快取時的實測），這次 run 已用同樣 window 與模型版本估過池內全部格式時扣 30 秒；context 的 native 統計快取由所有 run 共用，只節省實際時間，不影響預算，`native_statistics_cached`、`timing`、`wall_seconds` 也不放進 agent 看得到的結果（仍留在 tool_runs 的 response.json）。CNN 的工具快取本來就是每個 run 各自一份。
- `number_formats`（實驗設定，CNN 預設開）：協調者和 Quantization Policy 的 observation 附上這個模型與後端能執行的格式（INT 清單與 posit 的 (N, ES) 格網）、哪些評分工具能估哪一類（posit 權重：USE_SQNR／USE_BC／USE_OUTPUT_KL／USE_RECON_MSE／PREVIEW_POOL，不含 USE_HAWQ 和 STOCHASTIC／ADAROUND；posit activation：只有 USE_BC），以及 run 已用過的格式（每個格式出現在幾個池、被哪些成本表估過）與還沒試過的 posit 格網。格式表在 `formats.py`；`naming` 說明 posit 簡寫（`p6e0-3` 代表 p6e0、p6e1、p6e2、p6e3，參數要寫完整名稱）；格式參數被拒時，訊息會把簡寫展開成要寫的名稱；posit 的執行：權重在編譯期用 Universal 的 rounding 摺疊（8 bits 以下查表，以上直接轉換），activation 8 bits 以下用內嵌查表，以上走 posit runtime。LM（Qwen3）工具同樣開放這組格式（activation 另有 f16，INT activation 和權重一樣是 int4～int8；原生 BC 按格式快取，只補算缺少的格式；USE_SQNR 只估 16 bits 以內的 posit）；MoE 工具仍提供原本的 posit 清單。
- 登錄池前的可行性檢查（PROPOSE_CANDIDATE、QUANTIZE_CANDIDATE 的 precheck）：每個 site 都取最小候選（最小權重格式×最小激活格式，同一個分配同時達到兩個最小值）時，若 size 或 BOPs 仍超過硬上限，就以 `NO_FEASIBLE_ALLOCATION` 退回，不執行任何量化器工作、不扣額度。訊息列出各上限的最低占比，以及加入哪些較小的格式（ADAROUND／STOCHASTIC 不列 posit）就能達到上限。
- LM（Qwen3）的決策輔助（0.34，和 CNN 相同）：登錄池前的可行性預檢（權重或 activation 加哪個較小的位寬就能達到上限，格式寫完整名稱）、`run_facts`（LM 的路徑：新池含 USE_BC、ADAROUND 池、既有池再搜尋；設定：weight_rounding、weight_rounding_scope、weight_granularity、activation_symmetry、activation_range_method、activation_range_scope、model_transform）、`stop_review`、`search_review`、接受門檻 1 SE（`accept_min_paired_sigmas`，FULL_EVAL 結果附逐 window 的成對差異 `paired`）、噪音門檻 2 SE。LM 有 PREVIEW_POOL（GPU，0.36），但沒有開 auto preview：要不要預覽由 agent 或規則決定。STOP_REVIEW／SEARCH_REVIEW 會列出還沒有池提供過的格式（`formats_not_tried`，完整名稱），CNN 也一樣。
- 被涵蓋的池（Runtime，所有模型）：新登錄的池如果和另一個非搜尋範圍的池量化器相同、模型版本相同，而且每個 site 的候選都包含在那個池裡，登錄結果和 `candidate_pools` 的檢視就附上 `covered_by`（涵蓋它的池和說明：同一張成本表、同樣的上限下，MILP 不會比對涵蓋池的結果更好）。完全相同的池再次登錄時附 `already_registered`。只提醒，不拒絕。
- ACCEPT 的配對門檻（CNN）：配對增益超過 `accept_min_paired_sigmas`（1）個標準誤才接受。`vs_incumbent.beyond_noise`、run_facts 和 search_review 判斷「超過雜訊」用的是 `noise_paired_sigmas`（2），所以 1～2 個標準誤之間的配置可以被接受，但仍標示為雜訊內。
- `search_review`（需要 `run_facts`，CNN 預設開）：一個 RUN_SEARCH 指定的池（task_request 指定的，否則 active pool）都已有驗證過的配置，而且整個 run 已有至少 2 個驗證過的配置（`search_review_min_validated`）、相對 incumbent 都沒超過雜訊門檻，同時換量化器的路徑（run_facts 中 kind 為 new_quantizer）付得起，第一次就不委派，改回 `SEARCH_REVIEW`（run 的驗證紀錄、付得起的路徑、沒試過的設定值）。紀錄和預算不變時，同一個委派再送一次就照做。還沒驗證過的池不檢查，因為它的第一個配置是在測試這個量化器。只檢查委派給 Search 的 RUN_SEARCH，三代理／單代理變體直接呼叫搜尋工具時不檢查。
- `stop_review`（需要 `run_facts`，CNN 預設開）：有路徑付得起時，第一次 STOP 不結束 run，而是回 `STOP_REVIEW`（付得起的路徑、沒試過的設定值、最好的已驗證候選）；在花掉任何工具預算前再送一次 STOP 就結束。花了預算後再 STOP 會再檢查一次；沒有付得起的路徑就直接結束。

**變體**（`cnn-run --variant`）：
- `FOUR_AGENT`：預設。
- `THREE_AGENT`：Search 併入 Coordinator。
- `SINGLE_AGENT`：所有工具都由 Coordinator 直接執行。
- 三者的工具、資訊和預算都相同；規則式 policy 在三種變體下會得到同一個配置，只差在協調步數。

- 數值計算一律在獨立子行程（`mpq_worker.py`）裡執行：onnx-mlir venv 負責 native 編譯、BC、ORT；HTQ venv（CUDA PyTorch）負責 AdaRound、OS+ 搜尋和 HAWQ，由 `--gpu-python` 指定，檔案不存在時這些工具不提供。每次呼叫有自己的新資料夾 `runs/<run>/tool_runs/<action>/`；逾時會終止整個行程群組；同一個資料夾不會重跑。
- 參數在扣預算前先檢查。Runtime 只接受由已登錄的候選池和成本表重建出來、且完全相同的 search problem。成本缺漏一律拒絕，不當成 0；唯一的例外是候選池裡只剩一個候選的 site，它不影響決策，會被當成常數、不計入目標值，並列在 problem 的 `forced_sites_without_cost`。同一個候選不能重複編譯或評估。
- 做 search 和估計的角色看得到完整成本表；其他角色只看得到摘要。
- observation 只列目前模型版本的候選池、成本表和候選；舊的在 `history` 裡只列 ID。
- 工具產生的 evidence（診斷、條件量測、block 誤差）連同來源和重點摘要列在 `evidence_index`，所有角色都能用 `READ_EVIDENCE` 讀內容（可篩選 site 和欄位，占一步、不扣工具預算）。
- `cnn-run --disable-tool <ACTION>` 可以把某個工具排除在實驗之外（例如 `USE_HAWQ`）。
- `cnn-run --policy rule --rule-weight-formats int4,int5,int6,int7,int8` 可以改變規則式 policy 的權重格式（預設 int4／int6／int8）。
- 規則式另有 `--rule-estimators`（只建哪些表）、`--rule-min-candidates`（評估幾個候選）、`--rule-preview-quantizers`（JSON 清單：每個量化器建池並預覽，之後只用預覽最好的候選池）。
- CNN 實驗開始時，Runtime 先自動做一次 DIAGNOSE_RISK（在任何 Agent 行動之前，計入總預算），結果放在 evidence_index（`auto_diagnose_before_quantizer`）。
- `baseline_reference.json` 只供報告使用，永遠不會出現在 observation 裡。
- 各工具的實測結果在 `runs/qp_tool_checks_20261113/`；未做的項目見規格的 `IMPLEMENTATION_STATUS.md`。

## 真實 Transformer／MoE 工具（Qwen3-0.6B、OLMoE-1B-7B）

兩者共用 Runtime、角色、預算、候選池、成本表、搜尋工具（`common_tools.py`）與 evidence 機制；模型、資料與執行的假設都在各自的 adapter 裡。只提供在該模型上驗證過的工具。Qwen3 另有 GPU 工具（`lm-run --gpu-python`，預設 HTQ venv，檔案不存在時不提供）：`USE_SQNR`、`USE_HAWQ`、`QUANTIZE_CANDIDATE`（AdaRound；STOCHASTIC 在 CPU，沒有 GPU 也提供）、`PREVIEW_POOL`、`OS_PLUS`（只有 scale），說明見下表。MoE 沒有 SQNR、OS+、AdaRound、HAWQ 的 adapter，所以不出現在 action_guide 裡（MoE 的 SQNR 需要約 2.7 萬次單點 forward，標為 unavailable）。

| | Dense（`lm_tools.py`／`lm_worker.py`） | MoE（`moe_tools.py`／`moe_worker.py`） |
|---|---|---|
| site | 28 層 × q/k/v/o/gate/up/down＝196 個投影；embedding、tied LM head、norm、activation×activation MatMul 固定 FP32 | 有 calibration coverage 的 expert gate/up/down；coverage 為 0 的 expert 標 UNKNOWN，固定 BF16 權重／FP32 activation、不進搜尋，bytes 另計；router、attention、norm、embedding、head 固定 FP32 |
| 候選 | 權重 int4～int8 或 47 種 posit（預設 int4/6/8，INT 為 per-output-channel 對稱）× activation int4～int8、47 種 posit 或 f16（預設 int8／p8e1／f16，INT 用基線固定 range） | 權重 int4～int8、p6e1、p8e1 × activation int8／p8e1／f16；沒有 range 的 site 不提供 int activation |
| 估計 | `USE_BC`：native B＋C（`run_native_bc_pipeline.native_tables`），10 個 calibration 窗口可重現凍結基準表 | `USE_BC`：corrected BC（`dev_quant(corrected=True)`），FP32 狀態、FP32 路由固定；`REFRESH_SENSITIVITY`：在某個已編譯候選的量化狀態下重測（forward 用它自己的路由，backward 固定該路由、activation QDQ 用 STE，政策寫進成本表）；該候選的路由不再到達的 expert 成本為 null，要先用 `SELECT_SEARCH_SCOPE` 把它們固定在原選擇 |
| 執行產物 | `ONNX_MLIR_NATIVE`：native library＋1 窗口 smoke | `TORCH_STREAMED_QDQ`：不可變的 QDQ manifest（checkpoint／每個 expert 的格式／量化器／range／route 政策／程式 hash），載入並跑 1 個窗口驗證 |
| 品質 | NLL＝總 next-token CE／有效 target 數（PPL＝exp(NLL)，不平均各窗口 PPL） | 同左，但是 `DYNAMIC_SELF`（每個候選用自己的 hidden state 重新路由），附 routing audit 與實際 dispatch；`CONDITIONAL_EVAL` 是 FP32 路由重播的診斷，只當 evidence |
| 資料 | calibration：參考 run 的 WikiText-2 validation 10 窗口；validation／test：從未用過的 WikiText-103 train 文章，各取前 128 token，文章互斥並登錄到研究輪的 segments 掃描 | calibration：研究輪 stage 1 的 WikiText-2 validation 10 窗口；validation／test 同左 |
| caps | 參考 BC 表在同一候選子集上的 2-D chord knee（`mp_auto.auto_select`），loose／aggressive 依 CNN 規則 | 同左，資源只算搜尋範圍；BOPs 用 calibration route 數當 proxy |

Qwen3 的 GPU 工具（PyTorch 重播，量化器與 pass 的算術一致）：

| 動作 | 內容 | 數值對照 |
|---|---|---|
| `USE_SQNR` | 單點量化的 logits 平方誤差和（含 p8e1 activation），逐層重播 | native 編譯的單點 logits 雜訊，相對差 4e-5～2.4e-3（實模型 4 個選項） |
| `USE_HAWQ` | Tr(H)/參數數 × ‖ΔW‖²，Hutchinson；只接受 int8 activation、INT 權重的候選池；依 layer 分組以放進 12 GB GPU | tiny 模型的精確 trace（單位向量 HVP）落在估計 ±2.5 SE 內；實模型兩個 seed 排序 0.94，但 20–23% 的 trace 為負，與 BC 幾乎不相關（0.04） |
| `activation`（PROPOSE_CANDIDATE／QUANTIZE_CANDIDATE） | activation 量化器：AFFINE／SYMMETRIC（真正對稱：zero-point 0，scale T／(2^(b−1)−1)，C++ pass 的 BC 統計用 `MIXEDP_STATS_SYMMETRIC`）；range 方法 BASELINE_FIXED／MINMAX／PERCENTILE／MSE／KL（PyTorch 逐 tensor 校準，MSE／KL 依 `range_bits` 最佳化），最多 4 組 `overrides` 依角色與層範圍改方法。每個 tensor 一組 range，所有 INT 位寬共用；posit／f16 不受影響。range 或對稱不同的池要重算原生 BC | C++ 對稱參數與 Python 完全一致（tiny，220 項）；Qwen3 MINMAX 與 context range 差 ≤ 6.9e-6；每種方法 5–12 秒（GPU）；MSE 對稱 range 下 int8 的 C 比 affine 低 25%，p8e1 不變 |
| `PREVIEW_POOL` | 池的 SQNR 表（這次 run 已有涵蓋全部候選、同 window 數的就沿用）加一次 MILP；`preview.objective` = 最佳配置的預測損害 ÷ window 數，不同量化器的池可以直接比較。預留每個 window 60 秒 | Qwen3 aggressive、2 個 window、每 projection 9 個候選：每次 80 秒（SQNR 75 秒）；預設 4.45e7、MSE 對稱 range 4.43e7、PER_TENSOR 5.28e8 |
| `weight_granularity`（PROPOSE_CANDIDATE／QUANTIZE_CANDIDATE） | INT 權重 PER_CHANNEL（預設）或 PER_TENSOR（pass 的預設，`MIXEDP_WEIGHT_PER_CHANNEL=0`）；BC 的 B 用快取的原生曲率 G 乘 per-tensor ΔW（numpy），不需新的原生統計；SQNR、HAWQ、STOCHASTIC、AdaRound、編譯都依池的粒度 | pass 的 per-tensor 誤差與 numpy 完全相同（Qwen3 196 site）；B 為 per-channel 的 10.7–12.3 倍（中位數），C 不變 |
| `QUANTIZE_CANDIDATE` | `rounding_scope`（{roles, layers}）只對這些 projection 做 STOCHASTIC／ADAROUND，其他保持四捨五入。`rounding` STOCHASTIC（CPU，有 seed，所有 INT 權重格式，預留 180 秒，實測 int4＋int6＋int8 85 秒；沒有 GPU 時也提供）或 ADAROUND。ADAROUND 是 layer-local AdaRound（≤6-bit INT 權重，FP32 輸入）；BC 由快取的 native 曲率 G 加上 numpy 權重誤差計算，編譯時把 rounded 權重寫進 ONNX。每種 ≤6-bit 格式預留 1,500 秒（實測約 1,420 秒；int4＋int6 2,959 秒），逾時上限為預留的 1.5 倍；秒數不夠時在執行前以 `BUDGET_EXCEEDED` 拒絕 | G 重現 native B（rel 0）；pass 重新量化後 0 step 變化；實模型 BC knee 配置的 int4 site 換成 AdaRound 權重，validation NLL −0.038 ± 0.015。STOCHASTIC：pass 重新量化 0 step，B 為四捨五入的 2.00 倍（理論值），C 不變 |
| `OS_PLUS` | 只有 scale 的 OS+：q/k/v、gate/up、o、down 的輸入，折進 RMSNorm、v_proj 列或 up_proj 列；產生新模型版本與它自己的 range | FP32 logits 相對差 2.5e-7（tiny）、2.9e-6（實模型），ONNX 與 PyTorch 折回後的權重 bitwise 相同；實模型上 BC knee 配置放到轉換後的模型反而變差（NLL +0.0185），目標格式可用 `activation_format` 指定 |

Runtime 的跨模型檢查：
- compile 結果的 backend／artifact 種類必須和實驗的 `execution_backend` 相同（`BACKEND_MISMATCH`）；
- MoE 實驗的正式品質必須是 `DYNAMIC_SELF`（`ROUTE_MODE_MISMATCH`）；
- 成本表要記錄它對應的參考路由；和實驗的參考路由不同時，登錄或搜尋都會被拒絕（`ROUTE_CONTEXT_MISMATCH`）；
- worker 讀模型前會核對 ONNX、external data、HF／OLMoE checkpoint 的 hash；Qwen3 的編譯產物和 OLMoE 的 QDQ manifest（綁定 context、checkpoint、range、程式、route policy）在評估前都會再核對；
- held-out test 只接受 run 自己記錄的 context 和 test split（`CONTEXT_MISMATCH`）；
- Qwen3 BC 的 C 項一律用候選池的固定 range，即使只用較少的 calibration 窗口。

```bash
PY=../../venv/bin/python        # Qwen3（native）與 MoE 的搜尋；MoE 的數值工作由工作區 HTQ venv（CUDA）執行
# Qwen3
PYTHONPATH=src $PY -m agentic_mpq prepare-lm-context --output contexts/qwen3_YYYYMMDD
PYTHONPATH=src $PY -m agentic_mpq lm-check-evaluator --context contexts/qwen3_YYYYMMDD --splits validation
PYTHONPATH=src $PY -m agentic_mpq lm-run --context contexts/qwen3_YYYYMMDD --policy rule --output runs/lm_rule_YYYYMMDD
# 規則式的量化器設定（和 CNN 相同）：--rule-rounding、--rule-activation JSON、--rule-weight-granularity、
# --rule-preview-quantizers JSON（逐一建池並 PREVIEW_POOL，保留預覽值最低的池）
PYTHONPATH=src $PY -m agentic_mpq lm-evaluate-test --context contexts/qwen3_YYYYMMDD --run runs/lm_rule_YYYYMMDD
# OLMoE（--tiny：隨機的 3 層、8 expert 小模型，只驗證工程正確性）
PYTHONPATH=src $PY -m agentic_mpq prepare-moe-context --output contexts/olmoe_YYYYMMDD
PYTHONPATH=src $PY -m agentic_mpq moe-check --context contexts/olmoe_YYYYMMDD
PYTHONPATH=src $PY -m agentic_mpq moe-run --context contexts/olmoe_YYYYMMDD --policy rule --output runs/moe_rule_YYYYMMDD
PYTHONPATH=src $PY -m agentic_mpq moe-evaluate-test --context contexts/olmoe_YYYYMMDD --run runs/moe_rule_YYYYMMDD
```

`lm-check-evaluator` 和 `moe-check` 寫在 context 旁邊（`evaluator_check.json`、`m0_checks.json`、`fp32_reference.json`），只供報告使用，不會出現在 observation 裡。

## 驗證

在 `experiments/agentic_mpq/` 目錄下，先安裝 lint 依賴，再用 Ruff 檢查 `src/` 與 `tests/`：全部 Pyflakes 規則（F，例如未使用的匯入或變數、未定義名稱）及語法錯誤（E9）。

```bash
python -m pip install -e '.[lint]'
python -m ruff check src tests
```

功能測試可執行：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src ../../../HTQ/.venv/bin/python -m unittest discover -s tests -v
```

測試使用模擬 transport、JSON 圖與小型配置問題，不會發送 API 請求或啟動昂貴模型實驗。
