# 後續程式實作狀態

程式位於 [../agentic_mpq](../agentic_mpq/README.md)，與本規格包分開。共用模型沿用 `configs/llm_backend.example.yaml` 的 `claude-sonnet-5-5`。此頁記錄後續實作，不更改原封存／source manifest 的歷史宣告。

| 規格里程碑 | 目前交付 | 尚待完成 |
|---|---|---|
| M0 | 隔離的 legacy baseline plan／invoke、加性成本配置驗證、真實 HiGHS 接點；ResNet18 真實工具重現 CNN 基線 BC knee 配置（validation 逐圖一致） | 新 symmetric activation 路徑與新成本表；其他模型的 context |
| M1–M2 | QHHG JSON extraction、optional ONNX loader、有限 Residual／SwiGLU Pattern 與 source mapping | 真實 ONNX 模型驗證、外部權重 provenance、複雜 wrapper／Attention／MoE |
| M3 | 版本化 annotation API、結構交互候選保持未測狀態 | 真實統計與 Coverage 收集器、自適應 Calibration 追加 |
| M4 | 分層 Runtime 的可執行子集、父子 Grant、原子 snapshot、replay、接受／停止／回滾、離線回歸測試 | 完整 Action 專用 schema、所有資料依賴失效、Forward／Backward 與 API 預算整合 |
| M5 | 四角色 scripted mock 迴圈；OpenRouter adapter、能力探測與 LLM 帳本；ResNet18 真實工具與規則式 policy 的端到端迴圈 | 真實模型（live）在真實工具上的 run；LLM 用量併入 Runtime 預算 |
| M6–M8 | 未進入正式研究比較 | 三 Agent variant、同預算消融、OS+ 與後續方法 |

Demo 報告明確標示 `SYNTHETIC_DEMO`。其中的成本、編譯與品質數字只驗證控制流程，不代表模型量化效果。小型 HiGHS 驗證是真實求解，但輸入也是合成成本表。

原規格中尚未填妥的 Provider、Token／費用與請求限制仍保留；程式沒有替使用者猜測正式研究預算。有限 demo 預算只屬該離線整合案例。

## 本輪驗證紀錄

- 使用既有 `HTQ/.venv/bin/python` 執行 `PYTHONPATH=src python -m unittest discover -s tests`：72 項測試全部通過，包含真實 SciPy／HiGHS 小型求解。
- `demo --solver MILP_HIGHS` 完成 22 個動作；四角色、Search 補測／恢復、兩個候選的驗證與接受皆跑通。
- Demo 產物位於 [synthetic_highs_smoke](../agentic_mpq/runs/synthetic_highs_smoke/evaluation_report.json)，品質數值全部為合成 fixture，沒有模型 inference。
- `inspect-config` 確認共用模型為 `claude-sonnet-5-5`；`baseline-plan` 確認保留虛擬環境 interpreter 路徑與 legacy 量化語義，未執行模型。
- 尚未呼叫真實 OpenRouter API、驗證模型 ID 的線上可用性，或完成真實模型 baseline 重現。

## 2026-11-12 審查後修正

審查發現 live run 一定會失敗的問題，已修正並以離線測試驗證（89 項通過，未呼叫真實 API）：

- `Runtime.run` 回報工具結果時沒有傳 `task_id`，第一個委派給專業角色的任務就 `RESULT_MISMATCH` 崩潰。現在結果回到發出提案的任務。
- 模型 ID 改為 OpenRouter 的 `anthropic/claude-sonnet-5.5`；回應若帶日期版 canonical slug，由探測記錄後才接受。
- 請求改為 `tool_choice: "auto"`，不送 `parallel_tool_calls`（共用模型拒絕強制工具；OpenRouter 上該模型沒有 endpoint 支援平行呼叫參數）。
- 回應沒有呼叫或呼叫不合法時，依規格記成被拒提案（佔一步），並以 error tool result 回饋給模型，不再結束整個 run；LLM 預算用盡時正常停止（`LLM_BUDGET_EXHAUSTED`）。
- HTTP 錯誤保留截斷且遮蔽金鑰的錯誤訊息；`action_id` 由 Adapter 指派；ActionProposal schema 與 Runtime 驗證的欄位一致。
- 歷史只增不改：assistant 回覆原樣保留，`reasoning_details` 是否回傳由設定決定，並由能力探測的第二輪驗證。
- Observation 加入角色提示、各動作的參數說明、限制、目標、候選摘要與證據 refs。
- 新增 `probe`／`live-demo` 指令、持久化的 LLM 帳本（`llm_ledger.jsonl`）與 live 設定（`../agentic_mpq/configs/openrouter_live.yaml`）。
- MILP 解超出精確上限時，以縮小 1 ppm 的上限重解一次；沒有前一個 Incumbent 時拒絕 ROLLBACK。

仍未完成：真實量化工具（BC／SQNR 建表、編譯、selection validation）尚未接入 Runtime，因此 `live-demo` 只是讓真實模型操作合成 fixture 的 API 冒煙測試，不是研究結果。

## 2026-11-13 真實工具（ResNet18）

真實工具在 `../agentic_mpq/src/agentic_mpq/cnn_tools.py`，數值計算由 `mpq_worker.py` 在 onnx-mlir venv 的獨立子行程執行。設定沿用 CNN 基線比較（固定 A8；權重 int4～int8，對稱、per-channel；第一層和分類器固定 INT8；相同的資源模型和 caps），所以 Agent 的結果可以直接和 BC／SQNR／HTQ／HAWQ 比較。

| 角色 | 動作 | 實作 |
|---|---|---|
| Quantization Policy | `PROPOSE_CANDIDATE` | 候選池（格式子集），由 Runtime 登錄並版本化 |
| Search | `SELECT_CANDIDATE_POOL`、`SOLVE_MILP` | 子池（不可清空，也不可不可行）；在指定成本表和候選池上做 HiGHS 精確求解，可加 no-good cut 求次佳解 |
| Evaluation | `DIAGNOSE_RISK`、`USE_BC`、`USE_SQNR`、`FULL_EVAL` | 靜態風險統計；native BC 和 ORT SQNR 成本表（calibration 10／32／64 張）；validation 實測 |
| Coordinator | `REQUEST_COMPILE` | onnx-mlir native 編譯，加上有限輸出檢查 |

- 資料：基線那個從沒用過的 val shard（3572 張）以固定 seed 切成 Agent 選擇用的 validation（1000 張）和 held-out test（2572 張）。重新預處理後和基線凍結輸入的 sha256 一致。基線各配置在兩個子集上的數字從存下的逐圖結果重算，只寫進 context 的 `baseline_reference.json`，不進 observation。
- Runtime：
  - 參數在扣預算前檢查；
  - search 結果必須和由已登錄候選池、成本表重建出的問題完全一致；
  - 成本缺漏一律拒絕，不當成 0；
  - 同一候選不能重複編譯或評估；
  - observation 依角色顯示完整成本表或摘要；
  - 委派說明列出子角色各工具的成本。
- 規則式 policy（`policies.RulePolicy`）不用 LLM，可做端到端驗證，也可當規格中的規則式對照組。
- 端到端驗證（`runs/cnn_rule_smoke_20261113`，knee caps）：
  - 25 步全部成功，337 秒；
  - BC 和 SQNR 求出同一配置，再用 no-good cut 求出次佳的 BC 配置；
  - 兩個候選都編譯並在 validation 上評估（top-1 0.705 與 0.703），接受 0.705 的配置；
  - 被接受的配置就是基線的 BC knee 配置，1000 張 validation 的逐圖結果完全一致；
  - run 結束後的 `evaluate-test`：2572 張 test 上 top-1 0.6668，和基線逐圖完全一致（FP32 為 0.6960）。
- 測試共 100 項通過（其中 11 項用 fake worker 測真實工具的介面與 Runtime 檢查）。

仍未完成：
- 真實模型（live）在真實工具上的 run；
- LLM 用量併入 Runtime 預算；
- 工具成本仍是事先宣告的值，實際秒數只記在結果裡；
- symmetric activation、range 方法、OS+ 等 Quantization Policy 工具；
- 三 Agent 變體（M6）；
- ResNet18 以外的模型。

## 2026-11-13 Quantization Policy 工具（rounding、activation 量化器、OS+）

新 context `../agentic_mpq/contexts/resnet18_20261113b` 的 calibration 多了 `wide` 子集：從本機已有的 train shard 隨機抽 1024 張，涵蓋 202 類。validation／test 和前一版完全相同。

| 動作 | 內容 |
|---|---|
| `PROPOSE_CANDIDATE` | 可選 activation 量化器：affine／symmetric；range 為基線固定值，或在 wide 子集上用 MINMAX／PERCENTILE／MSE／KL 校正 |
| `QUANTIZE_CANDIDATE` | 權重 rounding：STOCHASTIC（有 seed）或 ADAROUND（GPU 逐層 AdaRound，1000 iterations，6 bit 以下；int7／int8 四捨五入） |
| `OS_PLUS` | 對指定 conv 的輸入逐 channel 選「不改／shift／scale／兩者」中輸出誤差最小者，折進 conv 並檢查 FP32 等價，產生新的模型版本；`NONE` 回到原模型 |

- 每個候選池都記錄量化器：rounding 權重檔、range 檔（含 sha256）和模型版本。成本表、候選的 ID、編譯都跟著量化器走；同一組格式在不同量化器下算不同的候選。
- 預先 rounding 的權重留在同一個 per-channel 格點上，pass 用四捨五入再量化一次後不變（編譯時檢查；實測最大偏移 1.5e-5 個步長）。
- 實測（`../agentic_mpq/runs/qp_tool_checks_20261113`、`runs/cnn_rule_adaround_20261113`）：
  - BC 改用 numpy 算權重誤差，和原生 BC 的相對差 1e-14；torch 執行器和 ORT 的 logits 差 8.6e-6；OS+ 改寫的 FP32 差 3e-5 以下。
  - AdaRound（int4＋int6，21 層，245 秒）：在 BC knee 配置上，validation top-1 0.705 → 0.719（逐圖配對 +1.4 ± 0.84 pp），loss 1.269 → 1.210（−0.059 ± 0.017）。用了 AdaRound 後 SQNR 選出另一個配置，validation 0.727（FP32 0.733）。這些只是工具驗證，不是預先登記的比較，也還沒看 test。
  - symmetric＋MSE range：validation 0.705、loss 1.268，和基線 affine 固定 range 幾乎相同。
  - OS+：shift 在稀疏的 ReLU 輸入上一律更差（0 不再落在格點上），所以只選 scale。用 INT8 權重當目標時，19 個 conv 的輸出誤差都下降 42–79%，但整模型在 BC knee 配置上的 validation 從 0.705 掉到 0.671：把 s 折進 W 會放大低位元權重的誤差（int4 下 18／19 個更差）。因此目標函數的權重格式改為 `weight_format` 參數；以 int4 為目標時只有 12／19 有改善，中位數僅 1%。
- 測試：113 項全部通過（HTQ venv；system python 因沒有 SciPy 跳過 9 項）。

## 2026-11-13 預算、變體與其餘工具

**預算**
- Runtime 資源新增 `llm_micro_usd` 和 `tool_seconds`：
  - LLM 請求先從發出請求的任務額度預留上限，再依回報費用結算（沒有回報就保留上限）；
  - 工具呼叫先預留時間上限估計，再依實測秒數結算。
- 委派時兩者都由 `requested_budget` 切給子任務，沒用完的退回。
- 子任務的 LLM 額度不夠時只結束該子任務，全域額度不夠才停止整個 run。
- 報告按角色拆分 LLM 費用。live 設定的單次輸出上限改為 4096，避免每次預留過大。

**變體**
- `FOUR_AGENT`、`THREE_AGENT`（Search 併入 Coordinator，提示合併 Search 的說明，並看得到完整成本表和配置）、`SINGLE_AGENT`。
- 工具、資訊和預算相同。
- 規則式 policy 在三種變體下得到同一個配置，協調步數依序減少。

**新增工具**

| 角色 | 工具 | 實測（ResNet18，`../agentic_mpq/runs/qp_tool_checks_20261113`） |
|---|---|---|
| Search | `RUN_SEARCH_BACKEND`（LP_RELAXATION_REPAIR、PARETO_BEAM） | 30 個 8-site 隨機問題：LP 修復 28/30、Pareto beam 21/30 達最佳；ResNet18 knee 的 BC 表上兩者都等於 MILP 解 |
| Search | `PROPOSE_VALIDATION_CANDIDATES`、`SELECT_SEARCH_SCOPE`、`SELECT_INTERACTION_SCOPE` | k 個彼此至少差 d 個 site 的配置；局部搜尋；挑選交互項 |
| Search | MILP 交互項 | 40 個隨機問題（含負交互）都等於窮舉最佳 |
| Evaluation | `ESTIMATE_PAIR` | 單站值和 SQNR 表完全一致；多數交互項占加總 ±5%，最大 −23% |
| Evaluation | `REFRESH_SENSITIVITY`、`CONDITIONAL_EVAL` | 條件 SQNR：參考點是「背景配置但該 site 為 FP32」。第一版以背景配置本身為參考，會懲罰任何改動（包括變好），已修正。修正後格式越粗成本越高，中位數為單站值的 3.4 倍，int4 排序一致 163/171 |
| Evaluation | `ESTIMATE_BLOCK` | residual block 非加成性 ±7.5% 內 |
| Evaluation | `USE_OUTPUT_KL`、`USE_RECON_MSE`、`USE_HAWQ` | 和 BC 的 int4 排序一致 90%、72%、80%；knee 配置和 BC 不同的 site 數為 2、5、6。這裡的 HAWQ 用 10 張圖、50 次 probe，和基線 HAWQ 的排序一致 79%，不是同一個方法 |
| Evaluation | calibration 子集（`EXTEND_CALIBRATION` 的能力） | BC 用 wide 前 64 張，和 pool 10 張的 int4 排序一致 96%（67 秒對 18 秒） |
| Evaluation | `DIAGNOSE_RISK` 的 activation 統計（`PROFILE_MORE`） | 各 channel 最大值分佈、零的比例 |
| Quantization Policy | activation 位元（A4／A6／A8） | knee caps 下 MILP 讓 12 個 site 用 A6、int4 權重從 9 個減到 3 個；實際編譯通過，validation 0.716（A8 的 BC knee 為 0.705，單次比較） |
| Quantization Policy | per-tensor 權重、posit 權重（p4e1／p6e1／p8e1） | per-tensor 的 INT 成本約為 per-channel 的 7–10 倍；per-tensor 全 int8 加兩個 p8e1 site 編譯通過，validation 0.732 |
| Coordinator | `REQUEST_PAIRWISE`、`REQUEST_REFRESH`、`PROFILE_MORE`、`EXTEND_CALIBRATION` | 委派給 Evaluation 的子任務，名稱表明用途 |

以上都是工具驗證，不是預先登記的比較。測試 163 項通過（HTQ venv；system python 因沒有 SciPy 跳過 32 項）。

**BC 的 activation 項與 per-tensor rounding（同日稍後）**
- **BC 的 activation 項 C**：
  - 候選池有 activation 選擇時，`USE_BC` 改算 B＋C。C 由原生流程的 grads 和 errors 統計得出，range 用候選池自己的（pass 推 scale 和 zero point 的公式和編譯時相同）。
  - 用原生參考 run 同一批 calibration 和 range 重算，C 和參考表完全一致（相對差 0，54 秒）。
- **p8e1 activation**：
  - 加入 activation 候選，只有 BC 能估價（ORT 無法模擬 posit activation），編譯會自動建 posit runtime。
  - C 的中位數：int6 0.048、int8 0.0035、p8e1 0.0025。
  - knee caps 下 MILP 選了 5 個 p8e1、13 個 A6，編譯通過，validation 0.708（A8 的 BC knee 為 0.705，單次比較）。
- **STOCHASTIC／AdaRound 支援 per-tensor**：固定全域最大值元素，pass 再量化後不變（偏移 0）。per-tensor int4 的 AdaRound 重建誤差：Conv_293 3.38→0.39、Conv_327 39.5→7.1。
- **symmetric range 的編碼**：8 bit 時是精確的 symmetric；4／6 bit 時 zero point 仍是 0，但 scale 略小，int4 頂端約 6% 被截。誤差統計、ORT 模擬和編譯用的參數一致。

### 仍未做

- **`REQUEST_MORE_CALIBRATION`**：calibration 的兩個子集已可直接選用，沒有另外追加資料的流程。也還沒讓 Agent 選擇用哪些圖（策略化的 `PREPARE_CALIBRATION`）。
- **ROTATION、OS+ 疊加 ROTATION**：規格中屬 FUTURE。
- **posit 權重的 STOCHASTIC／AdaRound**：未做。ResNet18 上 p6e1 權重在 21 個 site 都輸給 int6（成本 8–9 倍），rounding 補不了；要先讓 pass 支援有 scale 的 posit 權重才有意義。
- **posit activation 的模擬類 estimator**：ORT 無法模擬，只能用 BC。
- **其他模型**：只有 ResNet18；MobileNetV2、EfficientNet、LLM 的 context 尚未建立。
- **live 模型實跑**：真實工具上還沒有用 live 模型跑過，需要 API key。

## 2026-11-14 工具整合審查報告的處理

逐項核對 [reports/tool_integration_review_20261114.md](reports/tool_integration_review_20261114.md) 後，四項問題都屬實，已全部修正。每項都先寫回歸測試確認能重現，修正後才通過（`../agentic_mpq/tests/test_review_20261114.py`）。

| # | 報告內容 | 核對 | 修正 |
|---|---|---|---|
| 1 | OUTPUT_KL／RECON_MSE／HAWQ 指定 wide 時，worker 仍讀 pool | 屬實：`_simulator()` 和 `op_hawq()` 呼叫 `_calibration` 時沒帶子集 | 所有 estimator 統一經 `_estimator_inputs()`，依成本表標示的子集讀資料。真實 worker 驗證：OUTPUT_KL 用 wide 128 張、RECON_MSE 用 wide 128 張都能跑（修正前會超出 pool 64 張而失敗），pool 和 wide 前 64 張的結果不同 |
| 2 | 診斷證據無法跨角色讀取 | 屬實：其他角色只看得到雜湊引用 | 工具 evidence 連同來源（角色、任務、步數、動作）和工具產生的重點摘要登錄進 `evidence_index`，所有角色都看得到；新增各角色都能用的 `READ_EVIDENCE`（可篩選 site 和欄位，占一步、不扣工具預算，超過 2 萬字元要求篩選）。`DIAGNOSE_RISK`、`CONDITIONAL_EVAL`、`ESTIMATE_BLOCK` 會產生摘要 |
| 3 | OS+ 後規則式 policy 反覆選舊成本表 | 屬實，而且還有一個原因：規則式 policy 在轉換後的模型上仍用基線固定 range 提案，會一直被拒 | observation 只列目前模型版本的候選池、成本表和候選，舊的放在 `history`，只列 ID；incumbent 保留摘要供比較。規則式 policy 只用目前候選池量化器的成本表；模型轉換後改用 wide 256 張做 MINMAX 校正；同一任務裡被拒的提案不再重試。回歸測試：OS+ 後跑到 STOPPED，incumbent 屬於新模型版本，沒有量化器不符或過期的拒絕 |
| 4 | OS+ 接受 posit 目標格式，worker 卻會出錯 | 屬實 | precheck 只接受 INT 格式，在扣款和匯出圖之前就拒絕 |

- **USE_HAWQ 是否保留**：屬研究決策，未改預設。新增 `cnn-run --disable-tool <ACTION>`（可重複），被拿掉的工具不會登錄，run manifest 的 capabilities 會反映實際提供的工具。
- **測試數**：報告的 172 項，以及先前回報的 164 項，都包含重複執行。原因是幾個測試類別繼承了 `CNNToolTests`，把它的測試又跑了好幾次。現在共用的設定拆成不含測試的 `CNNHarness`，實際共 130 項不重複的測試，全部通過（system python 因沒有 SciPy／NumPy 跳過 15 項）。

## 2026-11-14 USE_HAWQ 保留為 Agent 可選的 criterion

依使用者決定，`USE_HAWQ` 保留在 Agent 可選的估計方法中。

- 新增 `hutchinson_probes` 參數（50／100／200），預設 100。
- ResNet18 實測（int4 site 兩兩排序的一致度）：

  | 設定 | 和基線 HAWQ 一致 | knee 配置和基線 HAWQ 不同的 site | 換 seed 的自身一致 | 時間 |
  |---|---|---|---|---|
  | 10 張、50 次 | 79–85% | 6 | 75% | 5 s |
  | 64 張、100 次 | 90–92% | 2 | 95% | 25 s |
  | 64 張、200 次 | 91% | 2 | — | 49 s |

- 和基線 HAWQ 剩下的差異，應來自模型差異（這裡是 BN 已折進 conv 的 ONNX 模型，基線用未折的 PyTorch 模型）和 probe 雜訊；兩者不能視為同一個方法。工具說明已附上這些實測值。

## 2026-11-14 複查報告的處理

[reports/pipeline_tools_recheck_20261114.md](reports/pipeline_tools_recheck_20261114.md) 對前次四項修正的複查結果和我的驗證一致。新提出的三項都屬實，已修正，並在 `../agentic_mpq/tests/test_review_20261114.py` 加了回歸測試（修正前都會失敗）：

| 項目 | 核對 | 修正 |
|---|---|---|
| [P1] 同一模型換量化器後，四 Agent 規則式 policy 漏掉搜尋 | 屬實：四 Agent 只看「是否已有任何候選」。重現結果：新量化器的候選／求解次數，四 Agent 為 0／0，三 Agent 為 1／1 | 規則式 policy 只計算目前候選池量化器的候選。該量化器有未求解的成本表或候選不足時，委派一次搜尋（每個量化器最多一次，無解時不會無限重試）。三種變體現在都是 1／1 |
| [P2] evidence 沒有版本與有效性標示 | 屬實 | 登錄時記下模型、圖、calibration 版本和所用的候選池與量化器；`evidence_index` 和 `READ_EVIDENCE` 的來源都標示 `current`（是否屬於目前的模型版本） |
| [P2] 舊 run 恢復後沒有 evidence 索引 | 屬實 | `resume()` 從事件紀錄重建索引，標示 `migrated` 且版本為未知（`current` 為 null） |

報告的完成度表與實際狀態相符，尚未完成的包括：
- 用 live LLM 操作真實工具；
- `REFRESH_SENSITIVITY` 目前是條件 SQNR，不是在量化背景下重算 BC 梯度；
- activation 只有 per-tensor 量化器；
- Agent 選擇 calibration 影像。

測試 133 項全部通過（system python 跳過 16 項）。

## 2026-11-14 Transformer／MoE 擴充（依 transformer_moe_extension_plan.md）

依計畫順序 T0 → T1 → T2 → M0 → M1 → M2 → X0 實作。X1（方法擴充）未做。live 整合需要 API key 和費用確認，也未做。

### T0 共用介面

- 搜尋工具（SELECT_CANDIDATE_POOL／SELECT_SEARCH_SCOPE／SELECT_INTERACTION_SCOPE／SOLVE_MILP／RUN_SEARCH_BACKEND／PROPOSE_VALIDATION_CANDIDATES）抽到 `common_tools.py`，CNN、LM、MoE 三個 adapter 共用。`Worker` 可指定 worker 腳本。
- 執行產物依 backend 驗證：
  - compile 結果必須宣告和實驗相同的 `execution_backend` 與產物種類，否則 `BACKEND_MISMATCH`；
  - Torch 路徑交出的是 QDQ manifest，不冒充 native library。
- MoE 語義：
  - 實驗設定可帶 `route_reference`（FP32 calibration 路由的 hash）和 `quality_route_mode`；
  - 正式品質不是該 route 模式時拒絕（`ROUTE_MODE_MISMATCH`）；
  - 成本表要記錄 `route_context`，它也算進 `table_id`。對應的參考路由和實驗不同時，登錄就拒絕；搜尋在求解前也會再檢查一次（`ROUTE_CONTEXT_MISMATCH`）；
  - `versions` 多了 `routes`，所以候選和 evidence 都帶著路由版本。
- 共用 prompt 加了跨模型族的通則：其他 route 模式或 route 背景下的量測只算 evidence；成本表裡未知（null）的成本不能當 0；正式接受要依實驗指定的 route 模式。`PROMPT_VERSION` 升為 0.9。
- CNN 既有回歸全部維持通過。

### T1／T2 Qwen3-0.6B（`lm_tools.py`、`lm_worker.py`，ONNX_MLIR_NATIVE）

| 驗收條件 | 結果 |
|---|---|
| 196 個唯一 site 映射正確 | 196 個 site_id／node 都唯一，q/k/v/o/gate/up/down 各 28 個。ONNX 權重是 `[in,out]`（輸出軸 1），Torch 是 `[out,in]`（輸出軸 0），兩種都記錄 |
| 三份資料按文章互斥 | calibration 是參考 run 的 WikiText-2 validation 10 窗口。validation（32 篇）和 test（64 篇）取自研究輪從沒用過的 WikiText-103 train 文章（以內容 hash 掃描），每篇取前 128 token，兩者沒有重疊，也排除 WikiText-2 的文章。新文章登錄在 `runs/agentic_lm_contexts/<context>/segments.json`，研究輪的掃描器已確認會把它們算成已用（10371 → 10379） |
| NLL／PPL／target 數正確 | `lm-check-evaluator`：FP32 native build 對 HF PyTorch，在 32 個 validation 窗口上逐窗口 NLL 最大差 3.1e-6，target 數 4064＝32×127，top-1 相同（NLL 3.1374，PPL 23.04）。tiny 模型差 < 7e-9 |
| 外部權重 hash 完整 | `model.onnx` 和 `model.onnx.data`（3 GB），以及 HF checkpoint／tokenizer 檔案都有 hash |
| 原量化語義下 BC 與舊基準一致 | run 內的 `USE_BC`（10 窗口、1204 s），B 和 C 的 2156 項都和 `runs/native_eps_fix_20261014/qwen3/table.json` bitwise 相同。登錄的成本表等於基準的 B＋C；量到的 range 和 context 的差為 0 |
| rule 完成建表 → 搜尋 → 編譯 → validation → 接受 | `runs/lm_rule_qwen3_20261114`：21 步、9 次工具呼叫、32 分鐘，STOPPED，沒有被拒的步驟 |
| 最後再做 held-out test | run 結束後只評一次：test（64 篇，8128 個 target）NLL 3.6218（PPL 37.40）。FP32 在 test 上的值沒有算 |

- **候選與 caps**：
  - MVP 子集是權重 int4/6/8 × activation int8／p8e1／f16。
  - caps 取參考表在同一子集上的 2-D chord knee（R＝0.620），基線（BC＋MILP）也在這個子集上重新搜尋，不和 GRID11 的歷史 knee 直接比。
- **接受的配置**：
  - 權重 bytes＝0.60×INT8，BOPs 剛好等於 cap。
  - 196 個投影中 185 個選 p8e1 activation，權重以 int4（111）和 int6（81）為主。
  - validation NLL 3.4117（PPL 30.32），FP32 是 3.1374。另一個候選（排除第一個解後的次佳解）是 3.4177。
- **HiGHS 的 gap**：次佳解的 BC 目標值 1878.158 反而比第一個解的 1878.324 低。兩者差 8.9e-5，在 HiGHS 預設相對 gap 1e-4 之內，所以第一個解只是「gap 內最優」。
- **沒提供的工具**：SQNR、OS+、AdaRound、HAWQ 等還沒有 LM adapter，所以不註冊。

### M0–M2 OLMoE-1B-7B（`moe_tools.py`、`moe_worker.py`，TORCH_STREAMED_QDQ）

- **執行方式**：
  - 逐層串流：每層從 BF16 checkpoint（mmap）讀出，轉成 FP32 放到 GPU。
  - 每層的運算都用 `olmoe_common`；量化器明確用 `dev_quant(corrected=True)`。
  - 層數、expert 數、top-k 和窗口長度都從 context 讀，不用研究腳本的常數。
- **資料**：抽 WikiText-103 文章要 pyarrow，HTQ venv 沒有，所以這一步（`draw_articles`）改用 onnx-mlir venv 執行，GPU 步驟只讀 token 檔。GPU worker 和研究輪一樣，加上 `qwen35_assets/gpu_deps`，並固定 OMP／MKL 執行緒數。
- **site**：
  - 有 calibration coverage 的 3051 個 expert projection 進入搜尋。
  - 沒有 coverage 的 7 個 expert（21 個 projection）標為 UNKNOWN：固定 BF16 權重／FP32 activation，不進搜尋；它們的 88 MB 列為固定儲存。
  - router、attention、norm、embedding、head 固定 FP32（4.77 億參數）。
- **資源**：caps 只算搜尋範圍；BOPs 用凍結的 calibration route 數當 proxy，FULL_EVAL 另外報告實際 dispatch 的 BOPs。knee R＝0.595（同一子集、12 次 MILP 全部最優、55 s）。

| 驗收條件 | 結果 |
|---|---|
| M0：FP32 動態路由對參考實作一致 | 實模型：串流動態 forward 對 transformers `OlmoeDecoderLayer`（逐層），2 窗口的逐窗口 NLL 最大差 2.1e-7。tiny（3 層、8 expert）對 transformers 整個模型：差 0 |
| M0：相同 FP32 的固定路由重播一致 | 實模型和 tiny 都 bitwise 相同。量化配置用自己的路由重播也相同。全 int4 權重時，36.7% 的路由槽和 FP32 不同 |
| M0：CPU／GPU 量化語義對齊 | 權重（int4/6/8、p6e1、p8e1、f16、bf16）和 activation（int4/8、p8e1、f16）共 45 項，GPU 和 CPU `Quantizers` 都 bitwise 相同 |
| M1：缺 coverage／range／配置不能當 0 | UNKNOWN expert 不進搜尋；成本表缺某個 site 時成本為 null，搜尋回 `MISSING_COST`；沒有 range 的 site 不提供 int activation；QDQ manifest 必須列出全部 3072 個 projection（缺一個就驗證失敗） |
| M1：route 背景變更讓相關成本失效 | 見 T0 的 `ROUTE_CONTEXT_MISMATCH`，有測試 |
| M1：corrected BC 與凍結基準一致 | run 內的 `USE_BC`：B 和 C 各 30510 項都等於 `runs/olmoe_proxy_refresh_20261022/table_static.json`（max rel 0）。路由等於 context 的 FP32 calibration 路由，recompute 差 0，量到的 range 等於固定 range |
| M1：rule 閉環以動態品質選最佳解 | `runs/moe_rule_olmoe_20261114`：21 步、9 次工具呼叫、469 s，STOPPED，沒有被拒的步驟。兩次 MILP 都是 OPTIMAL（3051 site、7.6／11.2 s），兩個候選都通過 manifest 驗證（activation hook 6102＝預期），再以 DYNAMIC_SELF validation NLL 選出較佳者 |
| M2：fixed／dynamic 分開報告 | FULL_EVAL 只有 DYNAMIC_SELF，附 routing audit 和實際 dispatch。`CONDITIONAL_EVAL` 是 FP32 路由重播的診斷，只當 evidence，並報告 route-shift 效應（tiny：+0.0027） |
| M2：refresh 的 forward／backward 語義可追溯 | `REFRESH_SENSITIVITY` 在已編譯候選的量化狀態下重算 BC：forward 用候選自己的路由，backward 固定該路由，activation QDQ 用 STE。政策字串、manifest hash 和路由 hash 都寫進成本表的 `route_context`，表也帶 `background_candidate_id`。tiny 上已實跑，包括在新表上 MILP |
| M2：證據版本跨 Agent 可讀 | evidence_index 的版本包含 `routes` |
| M2：實模型 | `runs/moe_m2_check_olmoe_20261114`（直接驅動 Runtime，不經 policy）。對 BC 的 knee 候選做 `REFRESH_SENSITIVITY`：該候選自己的 calibration 路由中，28% 的 token 位置 top-8 集合和 FP32 不同，而且 expert L14.E28 完全沒被路由到，所以這 3 個 projection 在新表裡沒有成本，直接求解時 MILP 回 `MISSING_COST`。用 `SELECT_SEARCH_SCOPE` 把它們固定在背景候選的選擇後，在 refresh 表上求解，得到改動 137 個 site 的新候選，validation NLL 2.36007（背景候選為 2.36130）。這是單次量測、沒有 paired CI，只算工具檢查。同一候選的 `CONDITIONAL_EVAL`：FP32 路由重播的 NLL 是 2.35173，所以 route shift 約占 +0.0096 |

- **OLMoE 閉環的結果**：
  - 接受的配置：3051 個 projection 中 2867 個選 p8e1 activation，權重以 int4（2299）和 int6（733）為主。
  - validation（DYNAMIC_SELF）NLL 2.3611（PPL 10.60），FP32 是 2.3131。另一個候選是 2.3613。
  - 33% 的 token 位置，其 top-8 expert 集合和 FP32 不同（平均重疊 0.955，最差的是第 7 層的 0.40）。
  - held-out test（64 篇）NLL 2.3438（PPL 10.42），FP32 是 2.2918。
  - 實際 dispatch：搜尋範圍每窗口的 BOPs 是 calibration proxy 的 0.965 倍。7 個 UNKNOWN expert 在 test 上全部被用到（7143 個路由槽，占 0.68%），以 BF16×FP32 計算，BOPs 約為搜尋範圍的 3.2%。這部分不在 caps 裡，報告時要另外列出。
  - 第一版的 dispatch 欄位拿 32 個 validation 窗口的量和 10 個 calibration 窗口的 proxy 直接相比（差 3.2 倍，就是 32/10），已改成每窗口比較，並把 UNKNOWN expert 分開列。run 裡兩筆 validation 結果仍是舊欄位；test 報告是新欄位。

- **只剩一個候選的 site 可以沒有成本**：`build_problem` 在某個 site 的候選池只剩一個候選、且成本表沒有它的值時，把它當常數（不計入目標值，也不當成某個選擇的 0 成本），並列在 problem 的 `forced_sites_without_cost`。其他情況下缺成本照舊回 `MISSING_COST`。refresh 結果會列出失去 coverage 的 site，並附上如何固定它們的提示。

### X0 變體

- 離線回歸：Qwen3 和 MoE 的 fake-worker 測試，在 FOUR／THREE／SINGLE_AGENT 下都用同一組工具、資料和預算跑到 STOPPED，選到的都是 validation 最佳解。
- tiny Qwen3 和 tiny OLMoE 的真實工具冒煙（四 Agent、規則式 policy）也都完成閉環和一次 held-out test。
- live 小規模整合需要 API key 和明確的費用上限，未做。

### 產生的檔案

- context：`../agentic_mpq/contexts/{qwen3,olmoe,qwen3_tiny,olmoe_tiny}_20261114`。
- run：`../agentic_mpq/runs/{lm_rule_qwen3,moe_rule_olmoe,moe_m2_check_olmoe,lm_rule_tiny,moe_rule_tiny}_20261114`。
- 文章登錄：`../onnx-mlir-layer-tune/experiments/mixed_precision/runs/agentic_lm_contexts/`。
- 較大的是 Qwen3 context 的 import 快取（2.9 GB）和 Qwen3 run 裡兩個候選的 library＋constants（5.7 GB）。都還保留，沒有刪除。

### 尚未做

- X1：Linear／expert 的 OS+、AdaRound、SQNR／HAWQ 等 Transformer／MoE adapter（Qwen3 部分已於下一節完成）。MoE SQNR 目前標 unavailable，不用固定路由 CE 或局部 MSE 頂替。
- MoE 的 `calibration_samples` 只接受完整的 10 窗口，因為較少窗口會讓部分 expert 沒有 coverage。LM／MoE 也還沒有 `EXTEND_CALIBRATION`。
- 128 token、batch 1、無 KV cache 以外的設定。
- live 模型在 LM／MoE 工具上的實跑。

測試 154 項全部通過（system python 跳過 23 項）。

## 2026-11-14 X1：Qwen3 的 SQNR、HAWQ、AdaRound、OS+

依使用者指示接著做 X1。四項都在 Qwen3 上完成 adapter，並逐項做了數值對照與能力登錄。MoE 的對應工具沒做，原因見最後。

- **執行方式**：
  - 這四項都在 GPU worker（HTQ venv）上以 PyTorch 重播。
  - 量化器沿用研究輪「與 pass 算術一致」的 `qwen3_swiglu_common.Quantizers`：posit 表移到 GPU；INT activation 的 scale／zero-point 是 device tensor（真除法）。
  - transformers 用匯出時的 4.57.6；onnx 來自 `qwen35_assets/gpu_deps`。
- **登錄條件**：只有 `lm-run` 拿得到 GPU worker 時，這四個工具才會登錄。

| 工具 | 內容 | 數值對照（`../agentic_mpq/runs/lm_tool_checks_20261114/`） |
|---|---|---|
| `USE_SQNR` | sqnr_tables.py 的定義：只量化該 site（權重與它的輸入／輸出 activation），其餘 FP32；N＝calibration 窗口所有位置與詞彙上 logits 平方誤差和。每層前段的 hidden 只算一次 | 逐層重播與整個模型的 logits bitwise 相同。對 native 編譯的單點量化 logits 雜訊：tiny 3 個選項相對差 ≤1.3e-4；實模型 2 窗口、4 個選項（含 p8e1、f16）相對差 4e-5～2.4e-3。實模型整張表（1764 個選項、10 窗口）405 s |
| `USE_HAWQ` | CNN 版的定義：Tr(H_W)/參數數 × ‖Q(W)−W‖²，H 是平均 next-token CE 的 Hessian，Hutchinson 估計。只算權重，所以只接受 activation 全為 int8、權重為 INT 的候選池。196 個權重同時做二階反傳放不進 12 GB，改為依 layer 分 4 組 | tiny：精確 trace（逐一單位向量的 HVP）在 1000 個 probe 的估計 ±2.5 SE 內（z＝−2.49、0.40、−0.02；第一個 block 換 seed 後是 −10.81，精確值 −10.71）。實模型：10 窗口、50 probe 約 5 分鐘；兩個 seed 的 trace 排序 Spearman 0.94；但 196 個 trace 中 40–45 個為負（CE 的 Hessian 不定），int4 成本與 BC 的 int4 成本 Spearman 只有 0.04 |
| `QUANTIZE_CANDIDATE`（ADAROUND） | layer-local AdaRound，int4／int6（int7 以上維持 nearest），在 FP32 投影輸入上重建 FP32 輸出（所有 activation 格式共用同一份 rounding）。rounded 權重存成 int8 code＋per-channel scale | 實模型 int4、196 個投影：1425 s，層輸出重建誤差中位數降到 nearest 的 0.48 倍。把 BC knee 配置的 111 個 int4 site 換成 rounded 權重編譯，pass 的 nearest 重新量化 0 step 變化；validation NLL 3.4117 → 3.3736，逐窗口配對差 −0.038 ± 0.015（SE，32 窗口；單次、未事先登記） |
| `OS_PLUS` | 只有 scale 的 OS+（投影沒有 bias，shift 無處吸收，所以不提供，名稱也標為 `OS_PLUS_SCALE_ONLY`）。group＝某層的 q/k/v 輸入、gate/up 輸入、o_proj 輸入、down_proj 輸入；1/s 精確折進 RMSNorm 權重、v_proj 的列（GQA：每個 KV channel 一個 scale）或 up_proj 的列。目標函數是 group 的輸出誤差（INT8 affine 輸入、指定格式的權重）。產生新模型版本 `m1:<hash>`，以及它自己的 min/max range | tiny：8 個 group 改了 6 個，FP32 logits 相對差 2.5e-7，ONNX 與 PyTorch 兩份折回後的權重 bitwise 相同；m1 上的 BC（native 統計轉換後的 ONNX）、編譯、驗證都走通。實模型（int8 activation／int4 權重目標、全部 112 個 group）：111 個被改（目標的中位數改善 22%），FP32 logits 相對差 2.9e-6、NLL 差 2e-7，折回權重 bitwise 相同；但同一個 BC knee 配置放到 m1 上，validation NLL 3.4117 → 3.4302（逐窗口配對差 +0.0185 ± 0.0040）。這個配置有 185 個 site 用 p8e1 activation，和 int8 的目標不符；把輸入縮小、權重放大，也讓 int4 權重更難量化（CNN 上也看到 OS+ 傷害低位元權重）。之後加了 `activation_format` 參數（int8／p8e1）讓目標可以對上；改用 p8e1 目標時仍有 96 個 group 被改（中位數改善 11%），group 層級的局部目標和整模型結果並不一致，p8e1 目標的整模型結果沒有量 |

- **BC 在 rounded 候選池上**：
  - `_native_bc` 會從 grads 統計結果攔截每個輸出 channel 的權重曲率 G（研究腳本本身沒改），連同 B、C、range 一起快取。快取鍵是模型、calibration 和 range。
  - 因此 rounded 候選池的 BC 不必再跑一次 20 分鐘的 native 統計。
  - 由 G 和 numpy 權重誤差重算的 B 等於 native 的 B（tiny：max rel 0）。
  - 但 B 是逐 channel 的權重誤差，不考慮輸入相關，而 AdaRound 正是利用輸入相關。tiny 上 BC 給 AdaRound 配置的目標值反而比 nearest 高（0.0616 vs 0.0581）。工具說明已提醒：rounded 權重宜用 SQNR 估價。
- **SQNR 與 BC 的比較**（實模型、knee）：
  - 各 site 內 9 個候選的排序 Spearman 中位數 0.983，最低 0.50。
  - MILP 選擇在 196 個 site 中差 55 個；SQNR 選的 p8e1 activation 較少（171 個，BC 是 185 個）。
  - 兩者的實際品質沒有比較。
- **模型版本**：
  - LM 的每個 op 都依請求中的 `model_version` 取 ONNX、range 和 PyTorch 權重；import 快取與 native 統計快取都以模型 hash 為鍵。
  - OS+ 只能套用在原模型上（不疊加），`NONE` 回到原模型。
  - m1 的 range 是 PyTorch FP32 量到的；native BC 自己量的 range 與它相差約 1e-6（tiny 7e-7），差值記錄在 `ranges_vs_context_max_rel`。
- **規則式 policy 修正**：
  - 單 Agent 下估計器失敗到預算用完時，`_coordinate` 回傳 None，Runtime 在 `record_result` 崩潰。
  - 現在改為沒有可做的估計就 STOP；同一任務中被拒絕過的估計器不再重試；`record_result` 也接受非 dict 的提案。
- **MoE 沒有做的部分**：
  - SQNR：3051 個 site × 9 個候選要約 2.7 萬次單點 forward，照現有方式不可行，維持 unavailable。
  - HAWQ：串流逐層執行時要做二階反傳，需要另寫。
  - AdaRound／OS+：expert 的輸入隨路由改變，重建資料與折回位置（router 之後、expert 之前）都需要另外設計。

測試 161 項全部通過（system python 跳過 24 項）。

## 2026-11-14 Transformer／MoE 審查報告的處理

逐項核對 [reports/transformer_moe_review_20261114.md](reports/transformer_moe_review_20261114.md)，五項問題都屬實，已全部修正。回歸測試在 `../agentic_mpq/tests/test_review_transformer_20261114.py`（16 項）。這裡沒有 git，無法退回修正前的版本比對，所以每項的重現方式寫在下表。

| # | 報告內容 | 核對 | 修正 | 驗證 |
|---|---|---|---|---|
| 1 | Qwen3 BC 的 C 項用 calibration prefix 重新量的 range，和 pool 編譯用的固定 range 不同 | 屬實。tiny、`calibration_samples=2`：native 量到的 range 和固定 range 最多差 36% | `_native_bc` 在 errors 統計建置前，把 site 節點的 range 換成 pool 的固定 range（m0 是 context 的，OS+ 版本是它自己的），其他節點保留量測值；沒有讀到 range 檔就報錯。另外報告 prefix 與固定 range 的差，快取鍵加上版本標記，修正前的快取不再使用 | tiny 2 窗口：14 個 site 的 INT C 全部改為依固定 range 計價；posit／f16 的 C 與 B 和修正前 bitwise 相同。10 窗口：C 與修正前最大相對差 9e-6（兩者 range 相差 5.7e-7） |
| 2 | 候選池可行性檢查把「最小 size 的配置」當成唯一下界 | 屬實，用報告的數字重現出 `INFEASIBLE_POOL` | `_feasible` 改為 size 與 BOPs 各自獨立的必要下界，只有某個下界超過上限才提前拒絕，其餘交給求解器判定 | 報告的例子通過；兩種下界超限仍會被拒絕 |
| 3 | 模型、產物的 hash 有記錄但沒驗證，快取鍵不完整 | 屬實（程式路徑） | Dense：讀 ONNX 的 op 開始前先核對 `model.onnx` 和 `model.onnx.data`，PyTorch op 核對 HF checkpoint；OS+ 版本也核對 `onnx_data_sha256`。模型快取鍵改為 protobuf＋external data 的 hash。編譯結果記錄產物 digest（.so＋constants），評估前核對。MoE：manifest 綁定 context.json 的 digest；執行前核對 checkpoint 分片、range 檔、程式 hash 和 route policy（refresh、評估、固定路由診斷都先核對再載入模型）。大檔若大小、mtime、inode 都和上次驗過的相同，就不重算 hash | 改了 external data、checkpoint 位元組、range 或 context 都會被拒絕；修正前產生的 tiny manifest 因為沒有 context 綁定、程式也已改動，被拒絕並提示重新編譯 |
| 4 | held-out 指令可把 run A 和 context B 錯接 | 屬實（程式路徑） | Qwen3、OLMoE、CNN 三個 held-out test 都先核對 run 記錄的 context digest，以及設定中的 test split（id 和 sample ids）；不一致回 `CONTEXT_MISMATCH`／`DATASET_MISMATCH`，沒有記錄 context 的 run 也拒絕 | 用另一個 context 時被拒絕且沒有寫出報告，用原 context 正常 |
| 5 | MoE 對缺 range 的 site 保留 p8e1／f16，但 worker 仍無條件讀 range | 屬實：研究函式 `quantized_layer` 遇到空的 range 會 `KeyError`（測試裡保留這個反向對照） | `_ranges_for` 讓 posit／f16 不需要 range（傳 None）；INT 缺 range 時明確報錯。BC 的 C 項對缺 range 的 INT 格式記為未知（null，不是 0），並與真正的非有限值分開列出 | 空的 range 也能建出 6 個 posit／f16 hook；INT 缺 range 會被拒絕 |

- **連帶影響**：
  - 快取鍵和 manifest 規則變了：真實 Qwen3 的下一次 BC 會重算一次 native 統計（約 20 分鐘）。
  - 已完成的 OLMoE run 若要再評估，需要重新編譯 manifest。
  - 已寫出的 test 報告不受影響。
  - Qwen3 先前 10 窗口的 BC 重現沒有受第 1 項影響：當時 native range 和固定 range 完全相同（rel 0）。
- **端到端重跑**：tiny Qwen3 和 tiny OLMoE 的規則式閉環都重跑過，validation 和 held-out test 的結果與修正前相同。
- **報告的「已知限制」**：屬範圍或研究限制，這次沒有改程式。
  - 每窗口的 dispatch 比較先前已修正。
  - evaluator_check／M0 仍只回報差值，不是每個 run 都必須先通過的門檻。
  - 自訂 `calibration_tokens` 的 provenance 仍未補。

測試 177 項，在 onnx-mlir 和 HTQ 兩個 venv 都通過（是同一組測試，不是 354 項）；system python 因為沒有 numpy／SciPy 跳過 38 項。


## 2026-11-15 結構化任務與 RETURN：規格補充，待 Claude 實作

已新增 [shared/task_handoff.md](shared/task_handoff.md)，並從 README 與共用契約 §25.14 連結。此項是文件與實作交接，**未修改 Runtime、Backend、RulePolicy 或數值工具**。

規格包含：

- TaskSpec 的目標、型別化 input_refs、可驗收 expected_outputs、重用與版本政策；Runtime 注入角色、任務與 Grant。
- RETURN 的 COMPLETED／PARTIAL／BLOCKED、output_refs、簡短摘要、未解項目及父任務的下一步建議。
- Runtime 核對產物來源／版本／coverage／validation context，從實際 Grant 結算用量，避免 agent 自報完成或數值。
- 正常 RETURN、局部步數／LLM 預算耗盡及全域 hard stop 共用 TaskResult；自動結束不額外呼叫 LLM。
- 父任務觀測、READ_EVIDENCE 讀取、巢狀委派、冪等與續跑、四／三／單 Agent 變體，以及 Prompt／RulePolicy 同步調整。

**目前尚未完成**：程式契約、來源索引、finalization、觀測欄位、Prompt／RulePolicy 修改與對應回歸測試。現有空 arguments RETURN 不會因新增這份文件就產生完整回報。Claude 應依該文件第 7 節實作，第 8 節驗收後再更新此狀態。

本次僅檢查規格中的 JSON 範例、文件引用與原始碼未變更；未重跑數值模型或付費 live API，先前 177 項測試紀錄不代表新契約已通過測試。

## 2026-11-15 結構化任務與 RETURN：實作完成（agentic-mpq-task/1）

依 [shared/task_handoff.md](shared/task_handoff.md) 第 7 節實作，並依第 8 節驗收。規格文件本身沒有改。這次沒有改動任何數值工具；新增或修改的程式如下：

- `taskflow.py`（新）：TaskSpec、ArtifactRef、OutputRequirement 與 RETURN 報告的形狀驗證；各委派動作可以要求的成果種類；依完成檢查產生報告的 `report_from_checks`；action_guide 的欄位說明。Runtime、backend 與 RulePolicy 都用這一份。
- `runtime.py`：
  - **成果來源索引** `state.artifacts`：pool、成本表、模型、候選、validation（量測結果的 store ref）、evidence 都記錄產生它的 task／action。
  - **任務關係**：`task_lineage` 記錄任務的上層鏈，子任務的成果也算父任務的。
  - **委派**：先驗證 TaskSpec，建立不可改寫的 TaskRequest 並存成 artifact。檢查包括：
    - 輸入引用必須已登錄且屬於目前版本；
    - 交付條件要能由接收角色可用的工具產生，methods／actions 必須是實驗實際提供的；
    - 子任務不能放寬父任務的 PINNED。
  - **版本**：PINNED 任務內不能做模型轉換或用 NONE 換版（`VERSION_PINNED`）。
  - **RETURN、局部步數耗盡、LLM 預算耗盡、全域 hard stop**：四者共用 `_finalize`，都做同一套逐項完成檢查並產生 TaskResult。其中：
    - agent 的回報要經過驗證：未登錄、別的任務的成果、或不在 ALLOW_INPUT 範圍內的引用回 `INVALID_TASK_OUTPUT`，過期回 `STALE_CONTEXT`，錯誤的 COMPLETED 回 `TASK_INCOMPLETE`，與檢查不符的 PARTIAL／BLOCKED 回 `TASK_STATUS_INVALID`；
    - 驗證失敗時任務與 grant 都保持開啟，這一步照樣計入步數；
    - Runtime 自己寫的報告不呼叫 LLM。hard stop 由最內層開始，不恢復父 agent。
  - **TaskResult**：存成不可變 artifact，帶完成檢查、成果來源、開始與結束時的版本、grant 實際用量（含子任務）、步數和子任務報告。它同時登錄到 `task_results` 與 `evidence_index`（`task_result:<id>`，可用 READ_EVIDENCE 讀）。
  - **observation**：
    - 新增 `task.request`（TaskSpec 與授權範圍）、`task.outputs`、`task.completion_preview`；
    - 新增 `child_task_results`（最多 16 筆）與 `child_task_result_index`（全部），都會標出引用目前是否仍可用；
    - 候選摘要加上 `validation_ref`，evidence_index 加上 `ref`。
  - **部分成果**：REQUIRE_KNOWN 的成本表若仍有 null 成本，是部分成果，可支撐 PARTIAL，但不能支撐 COMPLETED。ALLOW_UNKNOWN 時可以 COMPLETED，但必須以 LIMITATION 列出該表。
  - **舊 run**：沒有新契約的 run，必須用 `resume(..., migrate_legacy_tasks=True)` 明確遷移；仍有舊子任務在進行時拒絕續跑。遷移時舊任務標為 `LEGACY_UNSPECIFIED`，不推論為完成；舊成果只能作為輸入，不能算新任務的交付。
  - 版本號：state schema `agentic-mpq-state/0.2`，實作 0.2.0，`PROMPT_VERSION` 0.10。
- **Prompt**：
  - 共用 prompt 說明 TaskSpec、結構化回報、只引用已登錄的成果、狀態由 Runtime 檢查；
  - 各角色依規格 §6 補上各自要回報的內容；
  - 單 Agent 的 prompt 去掉了子任務相關的句子。
- `backend.py`：OpenRouter 回覆中的委派與 RETURN，先用同一套 validator 在本地檢查，錯誤以 tool result 回給模型；schema 的 `arguments` 加上欄位說明。`MockBackend` 的腳本步驟可以是依 observation 產生的函式。
- `policies.py`：
  - RulePolicy 的每個委派都帶 TaskSpec；
  - RETURN 依 Runtime 的 `completion_preview` 填寫，不會一律回 COMPLETED；
  - REQUEST_FULL_EVAL 會指名候選，Evaluation 也優先量測該候選。
- `demo.py`：fixture 工具改為提交真正的候選池與成本表（方法標為 `SYNTHETIC_FIXTURE`），腳本附上 TaskSpec，RETURN 依 preview 填寫。

### 驗收（`../agentic_mpq/tests/test_task_handoff.py`，21 項；另加 backend 本地驗證 1 項）

| 驗收條件 | 測試內容 |
|---|---|
| 正常委派與 RETURN | TaskRequest 綁定輸入、發出角色、grant 與版本；父任務看得到經檢查的 TaskResult（含 READ_EVIDENCE） |
| 錯誤完成宣告 | 沒有成果，或少於 min_count 時宣稱 COMPLETED 都被拒，任務與 grant 不關閉、該步照算；之後以 PARTIAL 正常回報 |
| 引用與來源 | 拒絕不存在、種類錯、其他任務的成果、未授權重用的輸入；ALLOW_INPUT 可重用輸入；子任務的成果算父任務的 |
| 量化版本 | PINNED 任務內 OS+ 被拒；ALLOW_MODEL_TRANSFORM 可交付新模型和新 pool，舊 pool 不能混入 |
| MoE／validation | null 成本：REQUIRE_KNOWN 不能 COMPLETED、可 PARTIAL；ALLOW_UNKNOWN 必須列 LIMITATION。實際產生的固定路由診斷 evidence 和另一個候選的量測都不能滿足 validation |
| 局部與全域終止 | 步數上限、LLM 預算耗盡、hard stop 都有 Runtime 報告；沒有多呼叫 policy；hard stop 由內向外結算 |
| 巢狀任務 | Evaluation 的報告回到 Search，Search 的報告回到 Coordinator；RETURN 的 tool response 配對到原 `(role, task_id)` |
| 預算與冪等 | 子任務用量只計一次，未用額度退回；相同 RETURN 重播不重複結算或 pop；存檔後續跑仍可正常 RETURN |
| 觀測持久性 | 之後再多 5 筆事件，子報告仍在索引中 |
| 非成功案例 | PARTIAL／BLOCKED 保留成果與原因；建議的下一步不會被自動執行 |
| 變體與舊資料 | FOUR／THREE／SINGLE 的 RulePolicy 報告都與檢查一致，SINGLE 沒有子任務報告；舊 run 必須明確遷移，不補寫虛構的完成報告 |

- **既有測試**：所有使用空 arguments 委派或 RETURN 的 fixture，都改為帶 TaskSpec，RETURN 依 preview 填寫（`tests/handoff.py`）。CNN／LM／MoE／synthetic demo 的四／三／單 Agent 規則式閉環全部維持通過。
- **真實工具確認**：tiny Qwen3 和 tiny OLMoE 的規則式閉環在新契約下重跑（`runs/{lm,moe}_rule_tiny_handoff_20261115`）。兩者都是 21 步、沒有被拒的步驟，5 個子任務都經檢查後 COMPLETED，validation 數值與先前相同。數值工具沒有改動，所以沒有重跑完整模型。
- **未做**：付費 live API 的實跑（需要使用者的 key）。prompt 變長後，LLM token 費用會照實計入 `llm_micro_usd`。

測試 199 項，在 onnx-mlir 和 HTQ 兩個 venv 都通過；system python 因為沒有 numpy／SciPy 跳過 41 項。

## 2026-11-15 結構化交接審查報告的處理

逐項核對 [reports/task_handoff_review_20261115.md](reports/task_handoff_review_20261115.md)。兩項待補強都屬實：修正前用 synthetic runtime 各自重現了一次，錯誤的 COMPLETED 都被接受。報告本身沒有改。

| # | 報告內容 | 修正 | 回歸測試（`../agentic_mpq/tests/test_task_handoff.py` 的 `BindingTests`） |
|---|---|---|---|
| 1 | 沒指定 pool 時，REQUEST_ESTIMATE 的 REQUIRE_KNOWN 以回傳的表當完整性的全集，表中整筆缺失的選項不算缺值 | Runtime 在委派前解析綁定，寫入 TaskRequest 的 subject_refs 與 `runtime_bindings`：每個 cost_table 交付條件都綁定一個 pool（subject_refs 中的 pool，否則 input_refs 中唯一的 pool，否則目前的 active pool）。沒有 pool、或有多個 pool 而沒指明時拒絕委派。完整性只由綁定 pool 在任務 targets 上的選項推導；沒有可用 pool 時不算完成 | 選項整筆缺失與成本為 null 都被拒（`TASK_INCOMPLETE`），完整的表通過；沒有 pool、兩個 pool 而未指明時，委派被拒；未指明時由 active pool 綁定 |
| 2 | REQUEST_REFRESH 只要求 input_refs 中有 candidate，成本表的背景綁定卻只看 subject_refs | REQUEST_REFRESH 的每個 cost_table 交付條件綁定唯一的背景 candidate（subject_refs 中的，否則 input_refs 中唯一的）。多個或無法確定時拒絕委派 | 一般表、其他候選背景的表都被拒，正確背景的表通過；兩個候選而未指明時，委派被拒 |

- action_guide 的委派說明加上這兩條綁定規則。
- **文件**：規格首頁、`shared/task_handoff.md` 開頭與共用契約 §25.14 的補充段落，都改為標示「已接入 Runtime（2026-11-15）」，原本的「尚未實作」敘述保留為有日期的歷史紀錄。`task_handoff.md` §2 末尾補上綁定規則。規格首頁中 LP／Pareto backend 的「待實作」，也補註 2026-11-13 起已由 `RUN_SEARCH_BACKEND` 提供。共用契約的 R17 是情境規則，沒有改。
- **既有測試**：兩個在「還沒有可用 pool 時委派成本表」的既有測試（OS+ 後的過期 pool 檢查、計時預算）照新規則會被拒，改為委派 DIAGNOSE_RISK evidence；它們原本要驗證的內容不變。
- **真實工具確認**：tiny Qwen3 規則式閉環重跑（`runs/lm_rule_tiny_binding_20261115`）：21 步，沒有被拒的步驟，validation NLL 6.224395629816746 與先前相同。RulePolicy 本來就明確指名 pool，所以沒有 Runtime 代為綁定。
- **仍未做**：live Claude 在新 Prompt 下的規劃、回報合規率與 token 成本；observation 體積與通訊效率的量測。

測試 202 項，在 onnx-mlir 和 HTQ 兩個 venv 都通過；system python 跳過 41 項。


## 2026-11-16 Agent 輸入大小控制：實作交接，待 Claude 實作

已新增 [shared/context_budget.md](shared/context_budget.md)，並接入規格首頁與 TaskRequest／RETURN 文件。此次只新增設計與驗收範圍，未修改程式、測試或 live 設定。

- 已核對前次補修，實際重跑 `test_task_handoff.BindingTests`，3 項全部通過；此次沒有重跑全部 202 項，也沒有執行付費 API。
- 第一階段記錄 observation／history／工具說明與最終 request 的大小；其後新增 READ_CONTEXT、受 task／版本約束的 scope 引用、角色與任務資料視圖，再處理歷史與硬上限。
- 數值工具仍用完整資料，LLM 預設讀摘要與引用；未展開內容需可查回，不能因此縮小合法候選全集。
- 歷史整理需維持完整 tool-call／result 配對，保留的 reasoning_details 原樣傳回；新歷史模式的 live 相容性另納入既有 probe 流程。
- 字元上限與 token 估算分開報告，最終送出的 messages＋tools 大小用於預算預留；超限須受控結案。
- RulePolicy 與 LLM 在 COMPACT 模式使用同一資料與查詢介面，三種 Agent 變體不額外取得隱藏資料或預算。

**目前尚未完成**：context.py、READ_CONTEXT、scope proposal 擴充、精簡 observation、有限 request history、設定／metrics／Prompt 修改與對應驗收。JSON 範例與文件連結檢查不代表這些功能已實作或已證明節省 token。


## 2026-11-16 Agent 輸入大小控制：實作完成（agentic-mpq-context/1）

> **2026-11-16 補記**：獨立審查找出 4 項缺口，已補修，見本檔最後一節「Context 審查報告的處理」。本節的 Prompt 版本（0.11）、測試數、benchmark 數字，以及「resume」「READ_EVIDENCE」「決策記憶」的敘述，都是補修前的紀錄。

依 [shared/context_budget.md](shared/context_budget.md) 完成 C0–C4。數值 adapter／worker 沒有改動；只縮減送進 LLM 的觀測、歷史與工具回覆。live API 沒有呼叫。

### 模式與版本

- **FULL**：舊的 observation，歷史 append-only，作為對照。沒有 `context` 設定的 run（包括所有既有 run 和 resume）一律是 FULL，不會被改寫。
- **COMPACT**：精簡 observation。歷史可設為 BOUNDED（有限歷史）或 APPEND_ONLY（只縮減單輪）。
- 兩種模式的工具、授權與預算完全相同；READ_CONTEXT 和 `target_scope_ref` 在 FULL 也能用。
- CLI 的 `cnn-run`／`lm-run`／`moe-run`／`live-demo` 預設改為 COMPACT＋BOUNDED，可用 `--context-mode FULL` 指定對照組；`probe` 預設改為 BOUNDED，可用 `--history-mode APPEND_ONLY` 跑舊的兩輪 probe。直接呼叫 Runtime 時，預設仍是 FULL。
- 版本：Prompt `agentic-mpq-roles/0.11`、action schema `agentic-mpq-action/0.2`（新增選填的 `target_scope_ref`）、`agentic-mpq-context/1`。三者與解析後的 context 設定都寫入 run_manifest。

### 各階段內容

| 階段 | 位置 | 內容 |
|---|---|---|
| C0 量測 | `context.py`（TokenEstimator、measure_request）、`backend.py`、`live.py` | 每次 request 記錄 `context_size`：總字元數，口徑與 `input_characters` 相同（messages＋tools 各自 json.dumps），並拆成 system／work_record／earlier_observations／observation／assistant／reasoning_details／tool_results／tools／framing，各區塊相加等於總數；附估算器版本與 token 估算。LLMLedger 與 backend 共用同一個估算器，ledger 摘要並列估算的 prompt tokens 與實際回報值，以及各角色 request 大小。Runtime 的 `llm_calls` 和報告的 `llm_by_role` 也記錄每次 request 的大小 |
| C1 查詢與 scope | `context.py`（ContextReader）、`contracts.py`、`runtime.py`、`backend.py` | READ_CONTEXT 是控制動作，所有角色都有：可讀 cost_tables／candidate_pools／candidates／evidence_index／task_results／targets 的索引或單一物件，支援 sites／fields 篩選、cursor 與 limit（預設 16、上限 64），回覆不超過工具回覆上限。每次讀取占一步，不扣工具預算。cursor 綁定查詢條件與索引快照（含項目內容），快照一變就回 STALE_CURSOR；單筆就超限時回 CONTEXT_READ_TOO_LARGE，附可用欄位，不截斷內容。`target_scope_ref` 綁定 run、task、版本與排序後的 targets：Runtime 在驗證前展開成明確 targets，工具收到的仍是明確清單；原始提案存檔，並作為冪等鍵。其他 task 的 scope、過期或不存在的 scope 都被拒。READ_EVIDENCE 沿用同一字元上限 |
| C2 精簡視圖 | `context.py`（project、index_entries）、`runtime.py`、`taskflow.py`、`policies.py` | 保留區：task 契約、runtime_bindings、完成預覽（matched_refs 至少保留 min_count 筆，並附總數）、版本、限制、預算、incumbent（含資源與版本）、最近的錯誤與子任務結果。pool／table／candidate／evidence 改為索引頁，含 total_count／has_more／next_cursor／snapshot；task 指定的輸入、incumbent 與目前最佳候選固定列出。成本表摘要附覆蓋率（以綁定 pool 與 task targets 計算，分開計已知、null、缺選項、缺列）。候選摘要不含完整 allocation。site 清單改為 scope 引用。委派共通契約只說明一次（task_contract），角色工具成本放在 delegate_roles，並記錄 guide_revision。超過 observation 上限時分三級縮減：先去掉 evidence 摘要、再縮小頁數；仍超限則回 CONTEXT_BUDGET_EXCEEDED。RulePolicy 在 COMPACT 只讀同一份視圖：索引有 has_more 時，先用 READ_CONTEXT 讀完（依快照快取）再使用，不把第一頁當全集 |
| C3 有限歷史 | `context.py`（HistoryManager）、`backend.py`、`runtime.py`、`storage` | 每個 (role, task) 保存所有回合。BOUNDED request 的順序是：角色規則＋程式產生的工作紀錄（已移出的回合送了什麼、Runtime 回了什麼；decision_summary 標為假設）→ 近期回合（舊 observation 換成 stub，assistant／tool 訊息原樣複製）→ 最新 observation。整理只在沒有待回結果時進行；兩次整理之間 view 只會往後附加。超限時依序減少保留回合、縮短工作紀錄，至少保留最後一組完整互動；最小合法 request 仍超限時，回 CONTEXT_BUDGET_EXCEEDED，不預留、不送出。重試沿用同一份已準備好的 request。完成的回合以內容定址存入 Artifact Store，索引寫在 `llm_histories.json`，resume 時依 role prompt 雜湊還原。COMPACT 下，過大的工具結果只回傳純量欄位與完整結果的 ref。CONTEXT_BUDGET_EXCEEDED 時，子任務以 Runtime 報告結案，根任務 hard stop，事件附上各區塊大小與上限。BOUNDED 模式需要同模式的 probe：probe 共三輪，第三輪在歷史整理之後；舊的 append-only probe 不能用於 BOUNDED |
| C4 設定與驗收 | `config.py`、`cli.py`、`context_bench.py`、tests | experiment config 的 `context` 欄位會驗證；各 run 函式接受 `context_settings`。新增 `context-bench` 指令：RulePolicy 透過假 transport 走真正的 backend 組裝流程，不呼叫模型或 API |

### 驗收

| 規格 §10 | 證據 |
|---|---|
| 完整性 | FULL 與 COMPACT 的 pool／table／allocation 內容雜湊相同：CNN fixture 三種變體、離線 benchmark 的 dense 與 MoE、tiny Qwen3／OLMoE 真實工具都一致 |
| 查詢可達性 | `test_context_reader`：分頁沒有重複或遺失，數值與原表完全相同；null、缺選項、未展開三者可區分；pool／candidate／task_result／targets 都讀得回 |
| Scope | 正確展開，原始提案存檔，replay 不重算；其他 task、過期、不存在、與 targets 同時給的 scope 都被拒；空 targets 的舊語義不變 |
| 修補不回歸 | `CompactBindingTests`：在 COMPACT 重跑三項綁定測試，全部通過 |
| 輸入上限 | 每次 request 都不超過上限（benchmark 與 `test_context_history`，含 tool schema 與 reasoning_details）；保留區過大時明確結案 |
| 工具協定 | 假 transport 逐次檢查：沒有缺結果的 tool call，保留的 reasoning_details 沒有任何改動，上一次的結果都在下一次 request 裡；有待回結果時拒絕整理 |
| 決策記憶 | 工作紀錄列出嘗試過的動作與結果；resume 後還原回合與整理狀態 |
| 費用與重試 | ledger 的預留依實際送出的大小計算；超限的 request 沒有預留也沒有送出；重試不重複附加 observation |
| 變體 | CNN fixture 三種變體在 FULL、COMPACT 及 COMPACT（目錄每頁 1 筆）下，得到相同的 incumbent、候選與工具次數；每頁 1 筆時多出 8 次 READ_CONTEXT，如實計為步數 |

測試 239 項（新增 35 項：`test_context` 13、`test_context_reader` 10、`test_context_history` 12），在 onnx-mlir 與 HTQ 兩個 venv 都通過；system python 跳過 46 項。既有的 `test_live` CLI 測試拆成兩項：明確指定 APPEND_ONLY／FULL 的舊路徑，以及新預設（三輪 BOUNDED probe 加 COMPACT run）。另新增一項：probe 沒涵蓋的歷史模式會被拒。

### 離線 benchmark（`runs/context_bench_20261116`，FOUR_AGENT，各 29 次呼叫）

Fixture 是合成資料：dense 為 196 site × 4 選項，MoE 為 3072 site × 6 選項，兩張成本表、3 個候選。表中數值是 request 的字元數；token 數是字元比例估算，不是 tokenizer 的量測值。

| 規模 | 模式 | 中位數 | p90 | 最大值 | 全 run 合計 | 歷史整理次數 |
|---|---|---:|---:|---:|---:|---:|
| dense | FULL | 129,745 | 362,623 | 425,193 | 4,465,336 | 0 |
| dense | COMPACT | 36,210 | 86,113 | 94,385 | 1,203,675 | 3 |
| MoE | FULL | 1,633,281 | 3,167,303 | 5,830,736 | 50,415,008 | 0 |
| MoE | COMPACT | 35,842 | 82,928 | 94,925 | 1,177,521 | 3 |

- 兩種規模下，FULL 與 COMPACT 的結果、工具次數與產物雜湊都相同。COMPACT 的 request 大小幾乎不隨 site 數增加。
- FULL 的 MoE 單次 request 最大約 583 萬字元（字元比例估算約 290 萬 token）。舊模式在 MoE 規模下很可能超過模型的輸入上限；這裡沒有查證實際上限。
- COMPACT 的最大值（94,925）接近 96,000 的上限，主要來自 coordinator 保留的近期回合。
- 這個 RulePolicy 用不到詳細資料列，所以 COMPACT 下 READ_CONTEXT 為 0 次。LLM 可能會查詢更多，查詢步數與費用要等 live 資料。
- 不能據此宣稱 token 或費用節省的比例，也不能當作量化品質結果。

### 真實工具確認

用預設的 COMPACT＋BOUNDED 重跑 tiny 規則式閉環：`runs/lm_rule_tiny_context_20261116` 與 `runs/moe_rule_tiny_context_20261116`。兩者都是 21 步，沒有被拒的步驟，5 個子任務都是 COMPLETED。validation NLL 分別為 6.224395629816746 與 6.203385298177014，pool／table／allocation 的雜湊與 2026-11-15 的 FULL run 完全相同。

### 尚未做與風險

- **live probe（BOUNDED）**：還沒執行。整理後的 request 前綴會改變；provider 是否接受、或是否丟棄之前的 reasoning 區塊，只有 probe 能確認。probe 失敗時，改用 `--history-mode APPEND_ONLY`（只縮減單輪），或用 FULL。
- **角色視圖**：四個角色看到同一套摘要與索引，沒有依角色調整展開內容（§3.2 只做到共通部分）。
- **工作紀錄**：只從移出回合的訊息產生，不額外呼叫 LLM 摘要。
- **resume**：只還原到最後一次記錄結果時的狀態。之後的半個回合不會保存；Runtime 的 reconciliation 規則不變。
- **READ_EVIDENCE**：仍是單次讀取，沒有分頁；需要分頁時改用 READ_CONTEXT 的 evidence_index。
- **歷史大小**：完整歷史（含 reasoning_details）存在 run 目錄的 Artifact Store，不寫進報告或 ledger。長時間 run 的磁碟用量尚未量測。

## 2026-11-16 Context 輸入大小控制：獨立審查

審查結果見 [reports/context_budget_review_20261116.md](reports/context_budget_review_20261116.md)。此次未修改實作、未呼叫 live API。

- 實際重跑 onnx-mlir venv 的 239 項測試，全數通過；另核對已存的 benchmark 及 tiny LM／MoE FULL／COMPACT 產物一致性。
- 額外離線重現 4 項缺口：COMPACT＋APPEND_ONLY 略過 request 硬上限；resume 重用 action ID；READ_EVIDENCE 封裝後超限而被二次縮減；長歷史只保留失敗次數，較早的未解原因不可查回。
- 主功能已接入，但仍待上述補修及驗收；角色資料視圖、BOUNDED live 相容性與實際 token／費用效果尚不能標示完成。

## 2026-11-16 Context 審查報告的處理

逐項核對 [reports/context_budget_review_20261116.md](reports/context_budget_review_20261116.md)，4 項都屬實。報告本身沒有改；live API 沒有呼叫。

| # | 報告內容 | 修正 | 測試（`../agentic_mpq/tests/`） |
|---|---|---|---|
| 1（P1） | COMPACT＋APPEND_ONLY 沒有檢查 request 上限，歷史累積後照樣送出 | APPEND_ONLY 仍不整理歷史，但完整 request（messages＋tools）超過上限時，在授權與預留之前回 `CONTEXT_BUDGET_EXCEEDED`，detail 註明 `history_mode: APPEND_ONLY`。FULL 沒有上限，行為不變 | `test_context_history`：照報告條件（上限 8,000）逐輪送出，超限那一輪沒有授權、傳送或用量紀錄，歷史不變；FULL 對照 15 輪全送。透過 `Runtime.run`：根任務停止 run；子任務以 Runtime 報告結案（`CONTEXT_BUDGET_EXCEEDED`），父任務繼續執行到 STOP |
| 2（P1） | resume 後 backend 的提案序號從 0 重來，新提案與已提交的 action ID 衝突 | `Runtime.attach(backend)` 綁定時傳入已提交的 action ID，新 ID 接在最大序號之後（FULL、APPEND_ONLY、BOUNDED 都適用）。模型回覆一被接受，就連同提案存進 `llm_histories.json`（BOUNDED）。resume 時：Runtime 已提交但結果未記錄 → 以原 ID replay，把已提交的結果補進歷史，不扣步數；提案尚未執行 → 執行一次；不屬於目前 task 又未提交 → 記為 `NOT_EXECUTED`（未執行） | 新檔 `test_context_resume`（真實 Runtime／ArtifactStore／backend，scripted provider）：execute → record_result → resume → propose → execute 得到新 ID 與目前結果；APPEND_ONLY 不存歷史但 ID 仍接續；已提交未記錄時以 replay 補上，步數不變，下一個 request 的每個 tool call 都有結果；未執行的提案只執行一次，再次 resume 不重複 |
| 3（P2） | READ_EVIDENCE 只檢查 content 的大小，加上來源等封裝後超限，回覆被縮成 `omitted_characters` 卻仍標示 SUCCESS | COMPACT 以完整回覆檢查（FULL 照舊只看 content 是否超過 20,000）。超限時回 `EVIDENCE_TOO_LARGE`，說明 content 與封裝各多大、選了幾列、約可放入幾列，以及可用 READ_CONTEXT 的 evidence_index 分頁讀取。`tool_reply` 不再縮減成功的 READ_CONTEXT／READ_EVIDENCE 回覆；萬一超限即報錯，不改成引用 | `test_context_reader`：照報告的條件重現（單一 site 915 個浮點數，content 11,935 字元，低於 12,000，加上封裝後超過）→ 可理解的錯誤；改選小欄位時原樣交付；兩列時提示「約可放 1 列」；成功讀取超限時 `tool_reply` 報錯，一般工具結果仍照舊投影 |
| 4（P2） | 工作紀錄只保留最近 24 筆，較舊的失敗只剩次數；observation 只有最近 3 筆錯誤，沒有查回入口 | 失敗與一般歷史分開：Runtime 事件記錄被拒提案的摘要（targets 數與前幾個、scope ref、純量參數、自述理由）、request_key、當時版本與提案引用。COMPACT observation 一律附上 `task_failures`：依「相同請求＋錯誤」合併，OPEN 在前，最多 8 筆，每筆有動作、對象、錯誤碼與訊息、次數、版本是否仍為目前版本，以及之後是否有相同請求成功（RESOLVED）或同一動作以其他請求成功。其餘用新的 READ_CONTEXT resource `task_failures` 分頁；帶 id 可讀完整訊息、每次發生與當時的提案。清單由 Runtime 事件產生，不受歷史整理影響，resume 後相同。工作紀錄的較舊回合計數也加上錯誤碼 | 新檔 `test_context_memory`（SINGLE_AGENT、BOUNDED、保留 1 回合）：4 種未解失敗加 1 個後來成功的失敗，再做 28 次讀取。第 35 次 request 中，工作紀錄已移出 33 個回合（只列最近 24 個），不再含這些失敗，但最新 observation 仍列出 4 個 OPEN（原因、對象正確）及 1 個 RESOLVED（這個區塊約 2,500 字元）；READ_CONTEXT 可讀回完整提案與訊息；resume 後 observation 與第一個 request 都相同 |

另外兩項小修改：

- READ_CONTEXT 的分頁改為以實際回覆的大小檢查上限。在 700–1,300 字元的上限範圍內，舊算法沒有發現超限；這次只是把上限保證做嚴。
- 判斷「相同請求」時，targets 不看順序。

驗證時，用 monkeypatch 把 #1、#2、#3 的程式還原成舊邏輯，再跑對應的新測試：#1、#3 的 4 項、#2 的 4 項全數失敗。#4 的舊 observation 沒有 `task_failures`，測試必然失敗。

**版本**：Prompt 升為 `agentic-mpq-roles/0.12`，READ_CONTEXT 的說明加入 task_failures。`agentic-mpq-context/1` 與 action schema `0.2` 不變，因為這次是補足規格既有的要求。

**測試**：251 項（新增 12 項：`test_context_history` 3、`test_context_reader` 2、`test_context_resume` 4、`test_context_memory` 3），在 onnx-mlir 與 HTQ 兩個 venv 都通過。

**重跑確認**（新目錄，舊產物保留）：

- tiny 規則式閉環 `runs/lm_rule_tiny_contextfix_20261116`、`runs/moe_rule_tiny_contextfix_20261116`：21 步，沒有被拒的步驟，5 個子任務都是 COMPLETED。validation NLL 6.224395629816746／6.203385298177014；pool、table、allocation 雜湊與 incumbent 都和補修前的 COMPACT run 相同。
- 離線 benchmark `runs/context_bench_contextfix_20261116`：兩種規模下 FULL 與 COMPACT 的結果與產物仍相同；協定檢查（缺結果的 tool call、reasoning 變動、沒有回覆的呼叫）都是 0。observation 多了 task_failures 區塊，Prompt 也變長，所以數字和前一版略有不同：

| 規模 | 模式 | 中位數 | p90 | 最大值 | 全 run 合計 | 歷史整理次數 |
|---|---|---:|---:|---:|---:|---:|
| dense | FULL | 130,120 | 363,485 | 426,947 | 4,482,234 | 0 |
| dense | COMPACT | 36,181 | 80,489 | 93,956 | 1,210,899 | 3 |
| MoE | FULL | 1,633,656 | 3,169,057 | 5,831,597 | 50,431,905 | 0 |
| MoE | COMPACT | 36,433 | 80,899 | 88,518 | 1,184,621 | 3 |

**仍未完成**：

- **角色資料視圖（§3.2）**：四個角色仍看同一套摘要與索引，只有工具授權與提示不同。C0–C4 只能說主流程已接入，這項驗收還沒完成。
- **BOUNDED live probe**：還沒執行，要等 API key。假 transport 的配對測試不能證明 provider 接受整理後的 reasoning history。
- **未解依賴**：task_failures 只涵蓋被拒的動作。子任務回報的 unresolved_items 仍在 child_task_results 與 READ_CONTEXT 的 task_results 中，沒有併入同一份清單。
- **費用與品質**：benchmark 沒有分頁查詢多、長歷史或 resume 的案例，也沒有實際 LLM 的 token、費用、延遲與品質數據。

## 2026-11-16 Context 補修：獨立複驗通過

結果見 [reports/context_budget_recheck_20261116.md](reports/context_budget_recheck_20261116.md)。前次 4 項問題已通過此次複驗；此次未修改實作、未呼叫 live API。

- 實際重跑 onnx-mlir venv 的 251 項測試，全數通過（19.422 秒）。
- 額外重驗原始 APPEND_ONLY 超限、READ_EVIDENCE 封裝邊界，行為正確。
- 跨角色委派／工具／RETURN 的中斷恢復維持原任務及回覆配對，已提交動作不重跑；另驗證 12 組失敗可完整分頁查回，resume 後一致。
- 核對已存 tiny LM／MoE 產物及品質與補修前一致；新 benchmark COMPACT 最大 request 為 dense 93,956、MoE 88,518 字元。
- 角色專屬資料視圖、BOUNDED live probe、實際 LLM 的成本與品質效果仍待完成，未因此次離線複驗而視為已驗證。

## 2026-11-23 第一次 live run 與子任務 LLM 額度補足

**live 冒煙測試**（`runs/live_smoke_qwen37flash_20261123/attempt.9PKZFa`）：模型 `qwen/qwen3.7-flash`，只用 Alibaba provider；tiny Qwen3、FOUR_AGENT、COMPACT＋BOUNDED，GPU 工具關閉。

- BOUNDED probe 通過，流程跑到 STOP：37 步、$0.017、544 秒。validation NLL 6.22467，規則式 6.22440（SE 0.0073），差距在雜訊內。tiny 模型只驗證協定，不代表量化品質。
- 37 步中 13 步沒有產出：
  - 5 次委派只給 2,000–3,000 micro-USD，子任務第一次請求要預留約 3,500，所以一個動作都沒做就結束；
  - 7 次 task_request 格式錯誤；
  - 1 次 3,072 個輸出 token 全用在 reasoning，回覆被截斷。
- 預留與實際費用差很多：中位數預留 6,101、實際 443 micro-USD。原因是輸入估計（字元數÷2，實際只有估計值的 0.46 倍）、1.5 倍 margin、32k 級距價格，以及輸出一律按上限計。

**修改（使用者選擇方案 A）**：子任務的第一次 LLM 請求如果額度不夠，Runtime 從上層任務剩下的 `llm_micro_usd` 補到剛好夠（`BudgetManager.top_up`、`Runtime._top_up_first_request`）。

- 補足記成 `LLM_GRANT_TOP_UP` 事件；子任務報告列出 `llm_top_up_micro_usd`。
- 上層也不夠時，照舊以 `LLM_BUDGET_EXHAUSTED` 結束。根任務和之後的請求都不補。
- 協調者 prompt 加註這條規則，Prompt 升為 `agentic-mpq-roles/0.13`。
- 測試 255 項（新增 4 項；原本「沒有 LLM 額度的子任務」測試改為：第一次補足，第二次拒絕）。

### 委派格式說明與一次列出所有錯誤（同日，使用者同意）

- **`delegation_examples`**：會委派的角色（FULL 與 COMPACT 都有），每個目前可用的委派動作附一份完整、合法的 arguments。內容由 `taskflow.example_delegation` 產生，帶入目前的 pool、該 pool 最新的成本表、候選（REQUEST_FULL_EVAL 優先用已編譯、未量測的）和會產生 evidence 的工具；還不存在的 id 用 `<...>` 佔位。
- **一次列出所有錯誤**：`validate_delegation_arguments`／`validate_task_spec` 把所有格式問題收集起來，一次拒絕全部列出（最多 12 條，其餘只計數）。只有一個問題時，訊息和以前相同。
- 測試 258 項（新增 3 項）。

**重跑冒煙測試**（`attempt.ikkWtn`，設定與第一次相同，輸出上限仍是 3,072）：

| | 第一次（9PKZFa） | 第二次（ikkWtn） |
|---|---:|---:|
| 步數 | 37 | 13 |
| 被拒的動作 | 9（格式 7、預算 1、schema 1） | 0 |
| 回覆截斷 | 1 | 0 |
| 一開始就結束的子任務 | 5 | 0（5 次都補足） |
| 費用／時間 | $0.017／545 秒 | $0.0057／186 秒 |
| validation NLL | 6.22467 | 6.22471（規則式 6.22440，SE 0.0073） |

- 協調者仍然只給子任務 1,000–2,000 micro-USD，靠補足才能送出第一次請求。所以 5 個子任務都只做了一個動作，第二次請求（RETURN）就因預算不足結束，報告由 Runtime 寫：4 個 COMPLETED，1 個 BLOCKED。目前的設計等於子任務只能做一步。
- 那個 BLOCKED 是 REQUEST_REFRESH：Evaluation 用了 USE_BC，沒有用條件量測，交回的表沒有以背景候選為條件。
- 只評估了 1 個候選（和第一次的第一個候選相同）。各只跑一次，模型取樣的變異沒有估計。

### 子任務 LLM 額度：依級距預留、委派時保證 3 次請求（同日，使用者同意 1＋2）

- **依 prompt 大小選費率**：`pricing.tiers`（`min_prompt_tokens` 由小到大、單價不能比下一級低，否則 CONFIG_INVALID）。預留用「估計 prompt 上限」所在的級距；沒有回報費用時，用回報的 prompt token 所在級距計費。估計值本來就偏高；實際用量超過預留上限時，後端照舊停下對帳。冒煙測試設定改為 Alibaba 的三級價格，輸入單價取寫入快取價（0.038／0.125／0.25，比一般輸入高 25%），輸出 0.13／0.4／0.8。
- **補足改為 3 次**：子任務第一次請求時，額度不到 3 × 這次預留額，就從上層剩餘補到 3 倍（`SUBTASK_MIN_LLM_REQUESTS = 3`：一個動作、依結果再做一次、RETURN）；上層付不起 3 倍就補到 1 次，再不夠才結束。事件多了 `covered_requests`。之後的請求不補。Prompt 升為 `agentic-mpq-roles/0.14`。
- 舊 attempt 沒有保存費率設定：已把當時的 `probe_backend.json`／`pipeline_backend.json`／`pipeline_budgets.json` 複製進 `attempt.9PKZFa`、`attempt.ikkWtn`；`run.sh` 之後每次都會複製進新 attempt。
- 測試 264 項（新增 6 項：級距預留、級距計費、平價設定、級距驗證、3 倍補足／退回 1 次／額度夠不補）。「沒有 LLM 額度的子任務」整合測試改成每次請求都花滿預留額的最壞情況：做 2–3 次後結束。

**第三次冒煙測試**（`attempt.T6ZQIN`）：

| | 第二次（ikkWtn） | 第三次（T6ZQIN） |
|---|---:|---:|
| 步數 | 13 | 16 |
| 子任務自己 RETURN／Runtime 代寫 | 0／5 | 4／0 |
| 子任務請求數 | 各 1 | 2、2、2、3 |
| 子任務第一次請求預留額 | 3,402–3,844 | 1,191–1,358 |
| 補足 | 5 次（補到 1 次） | 2 次（補到 3 次；另 2 次協調者給 5,000，夠了） |
| 被拒的動作 | 0 | 1（Evaluation 把候選 id 放進 targets，INVALID_TARGET，下一步自己改正） |
| 費用／時間 | $0.0057／186 秒 | $0.0063／191 秒 |
| validation NLL | 6.22471 | 6.22471（同一候選 `cfg:bee117f4947dd984a33d`；規則式 6.22440，SE 0.0073） |

- 這次流程是 TUNE_QUANTIZER → REQUEST_ESTIMATE（USE_BC）→ RUN_SEARCH（SOLVE_MILP）→ 編譯 → REQUEST_FULL_EVAL → ACCEPT → STOP，沒有 REQUEST_REFRESH，所以上次用錯工具的問題這次沒有機會出現，不能算已解決。
- 協調者的大 prompt（6–9 萬字元）估計值超過 32k，仍用高級距預留 8,184–10,500；實際 prompt 16k–24k tokens，都在基本級距。
- 新的限制：協調者 ACCEPT 第一個候選後就 STOP（理由「沒有負擔得起的下一步」），但 full_evaluations 還剩 2/3、backend_calls 5/6、LLM 額度約 $0.034、時間約 700 秒。三次 run 都只評估 1–2 個候選。各只跑一次，取樣變異沒有估計。

## 2026-11-23 第一次 ResNet18 live run（`runs/live_cnn_qwen37flash_20261123/attempt.34xsM1`）

設定：`qwen/qwen3.7-flash`（Alibaba）、FOUR_AGENT、COMPACT＋BOUNDED、knee、`contexts/resnet18_20261113b`；工具預算同 cnn-run 預設（40 步、tool_calls 24、backend 8、full_eval 6、tool_seconds 5400、7200 秒），LLM 上限 $0.30。

- 結果：STOPPED，35 步、792 秒（工具 174 秒，其餘是 LLM 延遲）、$0.0173（35 次請求，44.9 萬 prompt tokens）。
- 流程：PROPOSE_CANDIDATE（int4–int8 全部、per-channel、A8 基線 range）→ USE_SQNR（pool 10 張）→ SOLVE_MILP → 編譯 → FULL_EVAL → ACCEPT → STOP。只評估 1 個候選。
- 品質（和 11-13 規則式 run 配對比較；規則式設定＝BC／SQNR／HAWQ knee 基線）：

| | validation（1000） | test（2572） |
|---|---:|---:|
| live top-1 | 0.703 | 0.6792 |
| 規則式 top-1 | 0.705 | 0.6668 |
| 差（95% CI） | −0.2 pp [−1.8, +1.4] | +1.24 pp [+0.18, +2.30] |
| loss 差（95% CI） | −0.007 [−0.036, +0.023] | −0.040 [−0.061, −0.019] |

  量化器相同（NEAREST、affine A8 基線 range），差別只在配置：規則式候選池是 int4／int6／int8，Quantization Policy 這次選了 int4–int8 全部，MILP 用了 9 個 int5。所以 test 的改善最可能來自較細的格式格點，不是 Agent 搜尋本身；規則式用同樣格點的對照沒跑。只有一次 run、一個配置；validation 沒有差異。
- 35 步裡 16 步被拒。主要浪費：
  - **完整評估委派 4 次只成功 1 次**：FULL_EVAL 執行前要從 tool_seconds 預留 300 秒（`SECONDS_HINT`），但協調者在委派說明裡只看到次數成本（tool_calls／full_evaluations），看不到秒數，前三次只給 120 秒，子任務的 allowed_actions 裡沒有 FULL_EVAL（一個 LLM 額度用完、一個步數用完、一個回報 BLOCKED，中間有 2 次輸出截斷）。第四次給 300 秒才成功。共浪費約 11 步。
  - RETURN 回報格式錯誤 5 次（output_refs 要是物件、ref 格式等）；委派已有範例，RETURN 還沒有。
  - 協調者：RUN_SEARCH 要的 backend_calls 超過剩餘、REQUEST_COMPILE 把候選 id 放進 targets（tiny run 的 Evaluation 也犯過）。
  - 0015 子任務額度 10,000，第三次請求的估計 prompt 超過 32k，預留跳到約 8,700，額度不夠而結束（實際 prompt 只有 1.2 萬 tokens）。
- 協調者在 ACCEPT 後立刻 STOP，理由是「停下來保住這個結果」，但 incumbent 本來就不會因後續步驟遺失（ACCEPT 需要量測到改善）。還剩 full_eval 5/6、tool_calls 19、LLM 約 $0.28、時間約 6,400 秒。

### 規則式 int4–int8 對照與三項修正（同日，使用者同意四項）

**規則式對照**（`runs/cnn_rule_grid5_20261123`，新增 `cnn-run --rule-weight-formats`）：規則式改用 int4–int8 格點後，BC 候選 validation 0.697、SQNR 候選 0.703，接受 SQNR 候選；這個配置和 live run 的 incumbent **完全相同**（21 個 site 全同），validation／test 指標逐張相同。所以 live run 在 test 上比 11-13 規則式好的 +1.24 pp [+0.18, +2.30]（loss −0.040）全部來自格點（int4／int6／int8 → int4–int8），Agent 沒有額外貢獻。上一節「規則式用同樣格點的對照沒跑」已由此補上。

**修正**（Prompt `agentic-mpq-roles/0.15`，測試 267 項）：
1. 委派說明（`_guide` 與 COMPACT 的 `delegate_roles.tool_costs`）的工具成本加上執行時預留的 tool_seconds（`_tool_cost_view`），task_contract 加一句說明；委派時若 `requested_budget` 連一個能產出必要成果的工具（候選池、成本表〔含 methods〕、候選、validation、evidence〔限所列動作〕）都付不起，以 `BUDGET_INSUFFICIENT` 拒絕並列出各工具需求（`_check_grant_produces`，與 allowed_actions 用同一個 `_run_requirement`）。
2. 子任務的 observation 加 `return_example`：用目前完成檢查產生的 RETURN arguments（`report_from_checks`，即 Runtime 會代寫的內容）。
3. 協調者 prompt（三種變體）加入事實：後續步驟不會讓 incumbent 遺失，只有 ACCEPT 更好的候選或 ROLLBACK 會改變它，所以好結果不是 STOP 的理由。

**ResNet18 重跑**（`attempt.MdXepp`，修正後）：STOPPED（39/40 步，協調者說明是步數將盡），1,143 秒，$0.021。

- 流程：TUNE_QUANTIZER（int4–int8）→ USE_BC → SOLVE_MILP → FULL_EVAL 0.697 → ACCEPT → REQUEST_PAIRWISE（USE_SQNR）→ REQUEST_REFRESH（REFRESH_SENSITIVITY，這次用對工具）→ RUN_SEARCH（條件量測表的 SOLVE_MILP 因 reason_codes 格式被拒，子任務額度用完，該表從未用於搜尋）→ BC 表排除前一候選再解 2 次 → FULL_EVAL 0.698、0.702 → 各自 ACCEPT → STOP。
- 委派完整評估 3 次全部成功；RETURN 格式錯誤 0。被拒 6 次（輸出截斷 2、SOLVE_MILP 格式 2、委派少 task_request 1、候選 id 放進 targets 1）。
- 新問題：11 個子任務中 5 個以 LLM_BUDGET_EXHAUSTED 結束（4 個已做完工作）。子任務 prompt 每輪約多 2.5–3 萬字元，第三次請求的估計 prompt 超過 32k tokens 而改用高級距，預留額變成第一次的 4–6 倍；「3 × 第一次預留額」不夠。
- 三個候選兩兩配對比較都在雜訊內（top-1 差 ≤ 0.5 pp，CI 都含 0）；min_improvement 為 0，所以兩次 ACCEPT 是雜訊。
- test：0.6769（loss 1.3539）。對規則式 int4–int8（＝第一次 live 的配置）−0.23 pp [−1.05, +0.58]、loss +0.002 [−0.010, +0.013]；對 11-13 規則式（int4／6／8）+1.0 pp [0.0, +2.0]、loss −0.038 [−0.055, −0.020]。結論不變：差異來自格點，Agent 的搜尋沒有超過規則式。

## 2026-11-23 子任務額度逐次補足、Inferential Sensor 離線檢查（使用者同意的順序）

**修正**（Prompt `agentic-mpq-roles/0.16`，測試 266 項）：子任務前 3 次請求，每次額度不夠預留時都從上層補足差額（`_top_up_early_request`，事件含 `request_number`、`llm_limit_before`），取代「第一次補到 3 倍」；第 4 次起不補。ResNet18 live 設定的輸出上限改為 6,144。新增 `cnn-run --rule-min-candidates`。

**Inferential Sensor 離線檢查**（`runs/sensor_check_20261123`，設計與判定規則先寫在 `prereg.md`）：
- 感測器：成本表預測損傷 `T_BC`、`T_SQNR`；validation 隨機子集的快速評估 `Q_100`、`Q_200`。真值是不重疊的 800 張保留集 loss。
- 資料：knee 5 個配置（Agent 重跑的 BC 第 1–3 名、規則式 int4–int8 的 SQNR 第 1 名、11-13 規則式 int4／6／8）；aggressive 5 個（規則式 int4–int8，`--rule-min-candidates 5`：BC 第 1–4 名、SQNR 第 1 名；788 秒）。
- 結果：兩個資源點都是 **0/10** 組配對在保留集上有決定性差異（loss 差 ≤ 0.014，95% CI 半寬 0.004–0.033）。依預先登錄的規則，ResNet18 上「沒有可推估的差異」，**不進入 LLM 消融**。Spearman（5 個配置、無決定性差異）不解讀。
- 描述性補充（登錄外、用到 test）：唯一確認過的差異是格點（int4／6／8 vs int4–int8，test loss −0.040 [−0.061, −0.019]），在 800 張保留集上卻是 −0.011 ± 0.033，測不出來；兩張成本表都把它排對（T_BC 3.81 vs 3.05–3.19；T_SQNR 5422 vs 4246–4453）。表示 1000 張的 validation 本身解析度不夠，Agent 的 FULL_EVAL 也受同樣限制。
- 意涵：ResNet18 這個測試台在 knee／aggressive 上，候選之間的品質差異小於 validation 的量測雜訊；任何以品質比較的消融（感測器、4 vs 3 Agent 等）在這裡都只會得到「無差異」，只剩成本和步數可比。

### 讓 Agent 嘗試量化器選項與 OS+（同日，使用者同意四項）

查兩次 ResNet18 live run 的原因：QUANTIZE_CANDIDATE（AdaRound／STOCHASTIC）要預留 600 秒，協調者只給 Quantization Policy 300／500 秒，所以根本不在可選清單；OS+ 有提供（第一次委派是 PINNED，用了會被拒；第二次允許改模型），但沒被選；重新校正 range、低位元 activation、posit、per-tensor 都在 PROPOSE_CANDIDATE 裡但都用預設。Quantization Policy 在 run 一開始、沒有任何診斷資料時就被叫來，之後協調者沒再回頭調量化器。參考：規則式 AdaRound 比四捨五入（int4／6／8，配置也不同）validation top-1 +2.2 ± 1.6 pp、loss −0.055 ± 0.035，量化器選擇會造成分得出來的差距。

修改（Prompt `agentic-mpq-roles/0.17`，測試 268 項）：
1. 工具付得起：`Tool.seconds_fn`／`min_seconds`；QUANTIZE_CANDIDATE 依 rounding 預留（STOCHASTIC 60 秒；ADAROUND 每個 ≤6-bit INT 格式 210 秒，最多 630 秒），剩 60 秒就提供，實際秒數不夠時在扣任何預算前以 BUDGET_EXCEEDED 拒絕。委派範例改成 `{arguments, requested_budget}`，預算夠子任務對每個要求成果跑一次任一產出工具再多一次呼叫（以剩餘為上限；TUNE_QUANTIZER 的範例是 tool_calls 2、tool_seconds 630）。
2. 判斷依據：Quantization Policy prompt 說明各證據對應的機制（activation range 與 per-channel 分布 ↔ range 方法、symmetry、OS_PLUS；低位元權重誤差 ↔ rounding：ADAROUND 依 calibration 逐層擬合、STOCHASTIC 帶 seed 隨機）；協調者 prompt 說明先 PROFILE_MORE（DIAGNOSE_RISK）再 TUNE_QUANTIZER 可給 Quantization Policy 統計資料。
3. 協調者 prompt（三種變體）：量化器是可以重新決定的；拿到驗證過的候選後，換量化器並在相同資源上用 validation 比較最佳候選，是合理的下一步。
4. ResNet18 live 設定 `max_agent_steps` 40 → 60。

注意：2、3 是 prompt 改動，會影響 H3（Agent 依回饋選量化器）的結論；prompt 只寫機制，不寫「哪個選項比較好」。

**規則式 AdaRound 對照**（`runs/cnn_rule_grid5_adaround_20261123`，int4–int8、ADAROUND、knee）：AdaRound 實際 365 秒（3 種格式，約 122 秒／種）；validation 0.728（loss 1.198），比規則式四捨五入 int4–int8 高 +2.5 ± 1.6 pp、loss −0.065 ± 0.030；test 0.6925（FP32 0.6960、INT8 0.6944），比四捨五入 +1.32 pp [+0.34, +2.31]、loss −0.054 [−0.073, −0.035]。量化器選擇在 validation 與 test 都造成確定的差距。

**ResNet18 live（`attempt.Uq1wXz`，Prompt 0.17、60 步）**：STOPPED，17 步、347 秒、$0.0073。協調者照範例給 Quantization Policy tool_calls 2、tool_seconds 630，QUANTIZE_CANDIDATE 這次在可選清單裡，但 Quantization Policy 仍選 PROPOSE_CANDIDATE（四捨五入、int4–int8、A8）；協調者沒先做診斷。USE_BC → MILP → 評估 0.697 → ACCEPT → STOP（理由「沒有其他候選可評估」），沒有重新調量化器。被拒 2 次（Search 的 target_scope_ref 格式）。子任務每次都靠逐次補足（協調者照範例沒給 LLM 額度）。比規則式 AdaRound 低 3.1 ± 1.5 pp（validation）。
- 結論：工具可用性修好了，但機制說明式的 prompt 沒有讓這個模型去試量化器；同設定三次 live 的行為差很多（16／39／17 步）。H3（Agent 依回饋選量化器優於固定策略）目前在 qwen3.7-flash 上不成立：固定的規則式 AdaRound 明顯比 Agent 好。只跑一次，取樣變異未估計。

## 2026-11-23 ResNet18 live：Claude Sonnet 5.5（`runs/live_cnn_sonnet55_20261123/attempt.ZwxjQs`）

設定與 qwen 的 `attempt.Uq1wXz` 相同（Prompt 0.17、knee、60 步、同工具預算），只換模型為 `anthropic/claude-sonnet-5.5`（OpenRouter，只走 Anthropic），reasoning effort medium、輸出上限 16,000、逾時 300 秒；預留價格輸入 2.5（寫入快取價）／輸出 10 USD per M；上限 $5（使用者同意）。

- probe 通過。pipeline STOPPED，16 步、228 秒、**$0.70**（16 次請求，31.5 萬 prompt tokens、7 千 completion，reasoning 只有 58 tokens）。只被拒 1 次（Quantization Policy 的 RETURN 把 REQUEST_MEASUREMENT 當成建議動作，下一步自己改正）。
- 流程：TUNE_QUANTIZER → PROPOSE_CANDIDATE（預設 int4／6／8、四捨五入、A8）→ USE_SQNR（pool 32 張）→ PROPOSE_VALIDATION_CANDIDATES（k=3）→ 只編譯評估第 1 個（0.705）→ ACCEPT → STOP。理由：其餘候選的 SQNR 目標值幾乎相同，再評估不太可能改善（就位元分配而言這和離線檢查一致）。
- QUANTIZE_CANDIDATE 在可選清單、委派給了 700 秒，但沒用；也沒做診斷、沒重新調量化器。配置與 11-13 規則式完全相同（test 0.6668）。
- 比較（validation top-1）：Sonnet 0.705、qwen 0.697、規則式四捨五入 int4–8 0.703、規則式 AdaRound int4–8 0.728。
- 結論：較強的模型流程乾淨很多（被拒 1 vs 2–16），但同樣不試量化器選項；所以「不探索量化器」不只是模型能力問題，框架（Agent 選量化器時沒有證據、沒有理由認為量化器重要）也是原因。Sonnet 在 medium 幾乎不思考（58 tokens）。各一次 run。

## 2026-11-24 量化器預覽檢查（`runs/quantizer_preview_check_20261124`，`prereg.md` 先寫定）

問題：SQNR 預覽（量化器候選池的 SQNR 表〔pool 10 張〕在 knee 上限下的 MILP 最佳目標值，單位 logit 平方誤差）能不能便宜地比較量化器。新增 `cnn-run --rule-estimators`。6 個量化器（int4–int8、per-channel、A8）：

| 量化器 | 預覽 | validation loss | top-1 | 預覽成本（建池＋SQNR＋MILP） |
|---|---:|---:|---:|---:|
| AdaRound | 1,347 | 1.198 | 0.728 | 365＋23＋1 秒 |
| 四捨五入（基線 range） | 4,246 | 1.263 | 0.703 | 1＋22＋1 秒 |
| 四捨五入＋MSE range | 4,256 | 1.263 | 0.702 | 59＋22＋1 秒 |
| 四捨五入＋PERCENTILE 99.99 | 5,054 | 1.259 | 0.708 | 58＋18＋1 秒 |
| STOCHASTIC | 8,209 | 1.394 | 0.668 | 4＋19＋1 秒 |
| 四捨五入＋KL range | 107,734 | 5.438 | 0.091 | 60＋20＋1 秒 |

- 結果：15 組配對中 12 組決定性，預覽 **12/12 全對** → 依登錄規則「預覽可用」；Spearman +0.83（唯一順序不同的是 PERCENTILE vs 四捨五入／MSE，都不決定性）。
- 預覽能分出大的差異（AdaRound 好、STOCHASTIC 差、KL 崩壞），四捨五入／MSE／PERCENTILE 之間的細微差異在 validation 上本來就分不出來，無法判斷預覽在這種細差上的準度。
- 側面發現：KL range 讓 top-1 掉到 9%，比較像 KL 校正實作有問題，而不是方法本身；要另外查。預覽有擋下它。
- BC 預覽方向相反（四捨五入 3.05 < AdaRound 3.28），不能拿來比較量化器。
- 依結論規則，下一步是實作架構改法 A（Quantization Policy 用預覽比較量化器）＋B（先給診斷證據）。

### KL range 修正與架構改法 A＋B（同日，使用者同意五點並一起查 KL）

**KL 修正**（`mpq_worker._kl_threshold`）：ReLU 輸出大多剛好是 0，這個尖峰在合併直方圖時主導 KL，搜尋永遠停在最小門檻（最大值的 1/16），把大的 activation 全部截掉（例如 relu_7 [0, 0.29]，基線 [0, 5.09]）。改法：先把 0 那一格的計數換成相鄰格（0 本身任何量化器都表示得準）；非負 tensor 的 affine 量化用 256 個等級。模擬資料與真實資料都驗證：重跑 `q6_kl_fixed` validation top-1 0.091 → 0.699（loss 1.265），預覽 107,734 → 4,236（≈ 四捨五入 4,246）。量化器預覽檢查的結論不變：去掉 KL 後仍有 7 組決定性配對，預覽 7/7 全對。

**架構改法 A＋B**（Prompt `agentic-mpq-roles/0.18`，測試 272 項）：
1. 新工具 `PREVIEW_POOL`（Quantization Policy）：候選池的 SQNR 表（pool 10 張；同量化器同 calibration 的表已登錄就沿用）＋一次資源上限下的 MILP，回傳 `preview.objective`（logit 平方誤差，越小越好）、各格式數量、size／BOPs；表照 USE_SQNR 登錄，不登錄候選。成本 tool_calls 1、backend_calls 1、預留 150 秒。
2. Quantization Policy prompt 說明預覽可跨量化器比較、最後由 validation 決定（只寫機制）。
3. TUNE_QUANTIZER 的委派範例預算夠比較 3 個量化器：1 個最貴的池（ADAROUND 630 秒）＋2 個最便宜的池＋3 次預覽＋1 次呼叫（tool_calls 7、backend_calls 3、tool_seconds 1200，以剩餘為上限）。
4. B：CNN 實驗開始時 Runtime 先自動做一次 DIAGNOSE_RISK（在任何 Agent 行動之前、計入總預算，`RUNTIME_DIAGNOSIS` 事件），結果在 evidence_index。原本放在委派當下，會在協調者算好預算後才扣時間、讓「剩下全給子任務」的委派被拒，所以移到 run 開始。
5. 規則式基準可用預覽：`--rule-preview-quantizers`（每個量化器建池並 PREVIEW_POOL，之後只用預覽最低的池，建表與搜尋明確指定 pool_id；換模型版本會重新預覽）。另加 `--rule-estimators`、`--rule-min-candidates`。

**規則式＋預覽基準**（`runs/cnn_rule_preview_20261124`）：清單 6 種量化器，但子任務最多 8 步（與 Agent 相同），只預覽到前 4 種（四捨五入 4,246、AdaRound 1,347、STOCHASTIC 8,209、MSE 4,256），步數到上限後由規則從已預覽的選最低 → AdaRound → validation 0.728（loss 1.198，與規則式 AdaRound 同一配置），654 秒。第一次跑時規則在子任務被強制結束後直接 STOP（`cnn_rule_preview_20261124_steplimit`），已改成從已預覽的選。

**qwen live（`attempt.EpdUYG`，Prompt 0.18）**：開頭自動診斷成功；協調者照範例給 Quantization Policy tool_calls 7、backend_calls 3、tool_seconds 1,200；Quantization Policy 的可選動作有 PREVIEW_POOL、evidence_index 有診斷。但它只建了一個預設池（int4／6／8、四捨五入）就 RETURN，沒有預覽。之後 USE_SQNR → MILP → 評估 0.705 → ACCEPT → STOP。16 步、327 秒、$0.0068。配置與 11-13 規則式相同（test 0.6668）。
- 原因：協調者的任務是「建立一個候選池」（`expected_outputs` pool ×1，措辭照抄委派範例「Register a candidate pool of the formats to search.」），Quantization Policy 完成合約最低要求就回報。Sonnet 那次也一樣。
- 發現：在這個分層設計裡，子 Agent 只做到委派合約要求的程度，協調者又照抄範例的合約；探索要寫進合約（或範例）才會發生。工具、證據、預算、prompt 機制說明都不足以讓它們多做一步。

### 把比較寫進委派範例（同日，使用者同意第 1 項；Prompt `agentic-mpq-roles/0.19`，測試 273 項）

- TUNE_QUANTIZER 範例（有 PREVIEW_POOL 時）：目標「用 PREVIEW_POOL 比較至少兩種量化器設定（權重 rounding、activation range），交回候選池，在 decision_summary 指出預覽最低的」，pool ×2。Runtime 記錄每個池的預覽（`state.previews`），候選池清單顯示 `preview_objective`，COMPACT 標頭有 `lowest_preview_pool`；之後的委派範例改用預覽最低的池。

**qwen live（`attempt.4ed46B`）**：16 步、481 秒、$0.0077，**validation top-1 0.318**（loss 3.99）。
- 協調者保留了範例的結構（pool ×2、預算 tool_calls 7／backend 3／1,200 秒），但改寫了目標文字，拿掉 PREVIEW_POOL：「用不同量化器設定（例如 INT4 per-channel、INT4 per-tensor、混合精度）產生候選池…」。
- Quantization Policy 這次真的探索了：一個預設池（per-channel int4／6／8、A8），一個 per-tensor 權重 int4／5／6／8 加 activation int4／6／8 的池；但沒有預覽。
- 協調者接著用 active pool（最後建的 per-tensor 低位元 activation 池）建 BC 表 → MILP → 0.318；沒有 incumbent，所以直接 ACCEPT，然後 STOP（「不需要更多步驟」）。
- 發現：(1) 協調者會保留範例的結構（輸出種類、數量、預算），但會改寫文字；要一定被執行的要求必須是結構性的、Runtime 能檢查的。(2) 沒有比較的探索比不探索更糟（0.318 vs 0.705）。(3) 協調者沒有任何參考點判斷 0.318 很差（看不到 FP32／INT8 的精度），第一個候選就被接受。

### 預覽變成結構性要求＋參考點（同日，使用者同意兩項；Prompt `agentic-mpq-roles/0.20`，測試 274 項）

1. 新成果種類 `preview`（taskflow `ARTIFACT_KINDS`、TUNE_QUANTIZER 可要求）：PREVIEW_POOL 成功時以量化器 id 登錄（同一量化器只算一份），所以 `preview` ×2 = 比較了兩種量化器；Runtime 的完成檢查會擋（只預覽一種時 RETURN 範例是 PARTIAL）。有 PREVIEW_POOL 時 TUNE_QUANTIZER 範例要求 pool ×1＋preview ×2（範例預算不重複計算預覽：tool_calls 7、backend 3、1,200 秒）。
2. 參考點：`contexts/resnet18_20261113b/fp32_validation.json`（onnxruntime FP32、同一 validation 1000 張：top-1 0.733、top-5 0.890、loss 1.175，7 秒；不改 context.json）。`CNNContext.reference_quality()` 檢查 split 與模型雜湊，放進 config `reference_quality`；observation 的 `objective.reference` 顯示它；協調者 prompt 加一句事實：它是未量化模型在同一 validation 上的品質，量到的候選和它的差距就是量化的代價。

**qwen live（`attempt.8q1tSO`，Prompt 0.20）**：STOPPED，21 步、557 秒、$0.011，validation top-1 **0.701**（loss 1.274）。
- 協調者照抄了結構性要求（pool ×1＋preview ×2）與比較的目標文字。Quantization Policy 比較了兩種量化器：activation symmetric＋基線 range（預覽 5,711）與 symmetric＋MINMAX 重新校正（7,338）；兩種都比預設的 affine＋基線 range（4,246）差，也沒試 AdaRound（1,347）。
- 協調者接著用預覽較低的池（5,711）直接 RUN_SEARCH（用預覽建好的 SQNR 表，省掉 REQUEST_ESTIMATE）→ 0.701 → ACCEPT。之後又委派一次 TUNE_QUANTIZER，Quantization Policy 只是重新預覽同兩個池（表沿用），RETURN 因池不是本任務產生而被拒，改回報 PARTIAL → STOP。
- 被拒 3 次：REQUEST_COMPILE 的 target_scope_ref 格式錯、FULL_EVAL 把候選 id 放進 targets（第 4 次出現）、上面的 RETURN。第一個 TUNE_QUANTIZER 子任務在第 4 次請求時 LLM 額度用完（工作已完成，Runtime 代寫 COMPLETED）。
- 結論：比較這個步驟現在會發生，選預覽最低的池也正確；但要比較哪些選項，qwen 選得很差（只動 activation 對稱性與 range，沒有包含預設，也沒有 AdaRound），結果 0.701，低於規則式＋預覽的 0.728。

### 協調者根據資訊委派（同日，使用者要求；Prompt `agentic-mpq-roles/0.21`，測試 274 項）

使用者判斷 Quantization Policy 沒試 AdaRound 是因為協調者的委派內容照抄範例；資料支持：協調者的 observation 有開頭診斷的摘要（int4 權重誤差最高的層 layer3.0.conv2 8.3%、layer1.0.conv1 7.7%，outlier 最多的層），但它的理由只寫「還沒有候選池」，目標一字不差抄範例。改法：
- 委派範例只示範格式：`arguments` 帶目前的 id，objective 換成佔位（`OBJECTIVE_PLACEHOLDER`），expected_outputs 留空；另附 `output_templates`（該動作每種成果一份合法模板，min_count 1，TUNE_QUANTIZER 有 PREVIEW_POOL 時含 preview）。原樣送出會被拒，訊息同時指出「目標是佔位，請自己寫」與「從 output_templates 挑成果」。
- 預算範例保留，改由「範例的主要成果」計算（TUNE_QUANTIZER 仍含比較 3 個量化器的額度）。
- 協調者 prompt 加一句：委派內容要自己根據已知資訊寫（evidence 摘要、objective.reference、子任務結果）：目標說明試什麼與為什麼，expected_outputs 說明要什麼（要比較量化器就要求 preview ×k）；範例只示範格式。
- preview 成果種類與 Runtime 檢查保留，是否使用由協調者決定。

**qwen live（`attempt.5eh1hG`，Prompt 0.21）**：MAX_STEPS（60 步用完），1,706 秒、$0.037，incumbent validation top-1 **0.709**（loss 1.270）。
- 協調者這次自己寫委派，而且引用了診斷：「建立 ResNet18 的 MPQ 候選池……用 diagnose_risk 的證據保護敏感的 site（layer3.0.conv2、layer1.0.conv1、layer4.0.conv2），同時最大化壓縮」，要求 pool／model／preview 各 1。之前 3 次被拒（2 次 INVALID_ARTIFACT、1 次 expected_outputs 空白）才寫對格式。
- 但它把診斷讀成「位元分配要保護哪些層」，這件事 MILP 本來就會做；之後每次 RUN_SEARCH 的目標也都寫「保護敏感層」。Quantization Policy 只建了預設池（int4／6／8、四捨五入）並預覽一次（5,422），讀證據的格式錯誤加上一次無效回覆後 LLM 額度用完（PARTIAL，model 要求沒達成）。沒有試 AdaRound，也沒有比較其他量化器。
- 接著協調者一直在同一張 SQNR 表上找別的分配：6 次完整評估 0.705、0.703、0.709、0.701、0.699、0.698（都在雜訊內），接受了 0.709（min_improvement 0），用完 full_evaluations 6/6、backend_calls 8/8 和 60 步。後段被拒 7 次（FULL_EVAL 的 targets 錯誤 3 次、READ_CONTEXT 2 次、預算不足 4 次等）。
- 結論：「協調者根據資訊委派」做到了，但它從診斷推出的是分配層面的指示，不是量化方法；而且看不出分配層面的差異只是雜訊，把評估額度全部花在雜訊上。

### 雜訊可見＋ACCEPT 雜訊門檻、targets 錯誤訊息（同日，使用者同意 1 和 3；Prompt `agentic-mpq-roles/0.22`，測試 276 項）

1. 每次 FULL_EVAL（CNN）同時算出和其他已評估候選逐張配對的差異與標準誤（`quality.paired`，以目標指標 top-1 或 loss）；兩個候選的配對差異雜訊遠小於單次量測。`accept_min_paired_sigmas: 2.0`：ACCEPT 時若有和 incumbent 的配對資料，配對改善要超過 2 個標準誤，否則以 NO_IMPROVEMENT 拒絕並說明數值。候選清單（COMPACT 與 FULL）顯示 `vs_incumbent`（改善、標準誤、是否超出雜訊），`objective.noise` 說明這條規則，ACCEPT 的動作說明也提到。規則式被拒 ACCEPT 後改為 STOP，不會重送。
2. targets 裡出現非 site 的 id（`cfg:`／`pool:`／`table:`／`sha256:`／`scope:`）時，INVALID_TARGET 訊息直接說明「targets 只放 site id（或 [] 搭配 target_scope_ref）；cfg:… 是候選 id，應放在 arguments（例如 candidate_id）」。

**qwen live（`attempt.zEkpOs`，Prompt 0.22）**：STOPPED，14 步、308 秒、$0.0064，validation top-1 0.705（又是 int4／6／8 預設配置）。
- 協調者自己寫了目標「產生候選池並預覽不同量化方案的精度…」，但只要求 pool ×1、preview ×1；Quantization Policy 建一個預設池、預覽一次就回報。之後搜尋一次、評估一次、ACCEPT（沒有 incumbent）、STOP（理由「在可用預算與步數內已是最佳」，實際只用了 14/60 步、1/6 次完整評估）。
- 只有 1 次被拒（把 requested_budget 放進 arguments）；這次沒有出現 targets 錯誤。雜訊門檻沒有用上（只評估了一個候選）。
- 同設定附近的 qwen run 步數：16、39、17、16、16、21、60、14；行為（是否比較、何時停）每次差很多，單次 run 無法判斷一個框架改動有沒有效。

**qwen live（`attempt.VAI7XB`，Prompt 0.22，再跑一次）**：STOPPED，14 步、402 秒、$0.0076，**沒有 incumbent**。
- 協調者的目標又是「利用風險診斷保護敏感 channel」，要求 pool ×1、preview ×1。Quantization Policy 讀證據兩次失敗（READ_CONTEXT 格式、READ_EVIDENCE 超過 12,000 字元上限），建預設池（int4／6／8）、用 32 張預覽一次，LLM 額度用完（工作已完成）。搜尋 → 評估 0.705。
- 協調者沒有 ACCEPT 就 STOP，理由「最佳候選 0.705 低於 FP32 參考 0.733，在現有限制下無法保證恢復」：把參考點當成要達到的目標，結果整個 run 沒有交出任何配置。這是上一輪加參考點帶來的新失敗方式。
- 發現並修正一個實作錯誤：SQNR 表是所有 calibration 圖片的總和，預覽用 32 張時數值約為 10 張時的 3 倍（18,346 vs 5,422），不同張數的預覽不能比。PREVIEW_POOL 的 `preview.objective` 改成每張圖片的平均（另列 `objective_total`、`calibration_samples`），測試 276 項通過。之前的預覽檢查與規則式＋預覽基準都固定用 10 張，不受影響。

### 參考點說明與 STOP 前檢查（同日，使用者同意兩項；Prompt `agentic-mpq-roles/0.23`，測試 277 項）

1. 參考點說明改為：「objective.reference 是未量化（FP32）模型在同一 validation 上的品質：是尺度，不是目標。量化後的候選預期會低於它；差距顯示量化的代價與可能剩下的改善空間。」（協調者與單一 Agent 的 prompt 都改）；`objective.reference` 另加 `note`：「a scale, not a target」。
2. STOP 前檢查：還沒有 incumbent、但已有目前版本中編譯過、在 validation 量過、符合資源上限的候選時，Runtime 以 `NO_INCUMBENT` 拒絕 STOP，訊息列出可 ACCEPT 的候選（由好到差）；STOP 的動作說明也寫明。沒有任何驗證過的候選時照常允許 STOP。

**qwen live（`attempt.j3yfb1`，Prompt 0.23）**：STOPPED（有 incumbent），45 步、1,639 秒、$0.027，validation top-1 0.702（loss 1.292）。
- 兩項修正都生效：STOP 理由是「完整評估額度用完，6 個候選都沒超過 incumbent 0.702」，沒有再把 FP32 當目標；第一個候選就 ACCEPT 了。
- 協調者自己決定比較：目標「探索量化器設定，找出在限制下 validation top-1 最好的池」，要求 pool ×1、preview ×2。Quantization Policy 建了兩個池（預設基線 range、MINMAX 重新校正），但只預覽了 MINMAX 那個（每張 613），回報 PARTIAL。協調者於是用唯一有預覽的 MINMAX 池（預設池以前量過約每張 542，較好）。
- 之後 6 次完整評估都在這個池的分配變化上：0.702、0.700、0.701、0.698、0.700、0.693；配對差異 −0.009～+0.002、標準誤 0.003～0.007，全部在雜訊內。
- FULL_EVAL 把候選 id 放進 targets 仍出現 3 次：新的錯誤訊息讓它下一步就改對，但每個新的評估子任務都會再犯一次（子任務歷史從頭開始）。

### 自動預覽新量化器的池、candidate 工具的 targets 放寬（同日，使用者同意；Prompt `agentic-mpq-roles/0.24`，測試 279 項）

1. `auto_preview_pools`（CNN 實驗預設開）：PROPOSE_CANDIDATE／QUANTIZE_CANDIDATE 登錄新池後，Runtime 立刻跑一次 PREVIEW_POOL（10 張），結果放在該動作的 `auto_preview`；預覽成果算在建池的子任務名下（可滿足 preview 要求）。費用先扣整體（root）預算；整體預算已全部分出去時改扣該子任務的額度；兩邊都不夠就回報 FAILED，不影響建池。TUNE_QUANTIZER 範例預算因此不再包含預覽（tool_calls 4、tool_seconds 750）。規則式直接採用 `auto_preview` 的值，不重複預覽。`_run_tool` 新增 `grant` 參數讓 Runtime 自己的量測可以指定扣哪個額度。
2. REQUEST_COMPILE／FULL_EVAL 的 targets 若只放了自己的 candidate_id，Runtime 視為空（這兩個工具只作用在候選上）。其他非 site 的 id 仍以 INVALID_TARGET 拒絕並附明確說明。

**qwen live（`attempt.VwisM9`，Prompt 0.24）**：STOPPED，27 步、818 秒、$0.015，incumbent validation top-1 0.705。
- 第一個 TUNE_QUANTIZER：預設池（int4／6／8），自動預覽每張 542 → 0.705 → ACCEPT。
- 協調者**自己**再委派一次 TUNE_QUANTIZER（「用其他精度配置產生新池，找超過 0.705 的候選」）；Quantization Policy 提出新量化器：activation symmetric、activation 位元可選 int4／6／8、權重 int4–int8＋p8e1；自動預覽每張 **310**（預設 542）。搜尋出的配置用了 int6 activation 換取更多權重位元，validation **0.715**（loss 1.236）。這是 Agent 第一次自己找到比預設好的量化器。
- 但和 incumbent 的配對差異：top-1 +1.0 pp（標準誤 0.85，1.2 個標準誤），loss −0.033（標準誤 0.020，1.7 個標準誤），都沒超過 2 個標準誤的門檻；協調者看了 vs_incumbent，沒有嘗試 ACCEPT。
- 接著 RUN_SEARCH 要求 backend_calls 5，但只剩 4，被拒（訊息只有「Child request exceeds its parent grant」）；協調者把它讀成「沒有後端呼叫可用」，以 33 步、4 次完整評估、4 次後端呼叫尚餘的狀態 STOP。
- 被拒 3 次（RETURN 多了 reason_codes、tool 參數 JSON 不完整、expected_outputs 少 subject_refs）；這次沒有 targets 錯誤。

## 2026-11-24 決策 sensor 離線重播（`runs/decision_sensor_replay_20261124`，`prereg.md` 先寫定）

問題：推論型 sensor（另一個 qwen 呼叫當評審，看協調者當時的 observation 和它的決策）能不能抓到「太早 STOP」和「浪費的下一步」，又不對正確決策亂報？加上 Runtime 算出的事實（各路徑是否付得起、每個池的量化器設定、沒試過的設定值、配對比較）有沒有幫助？

資料：9 次提供 AdaRound 的 qwen run（prompt 0.17–0.24），51 個決策點（已有 validation 候選之後的協調者回合）：PREMATURE STOP 7、JUSTIFIED STOP 1、POOR 6（全是同一池的重複配置搜尋）、GOOD 36。I0 = 只有 observation＋決策；I1 = 再加事實。各 3 次、多數決。306 次呼叫，$0.167，約 15 分鐘。執行前修正兩處並記錄於 `notes.md`。

| | 抓早停（≥75%） | 抓浪費（≥50%） | GOOD 誤報（≤25%） | 通過 |
|---|---|---|---|---|
| I0 | 5/7 | 3/6 | 3/36 | 否 |
| I1 | 7/7 | 6/6 | 13/36 | 否 |

依預先登錄的規則：兩臂都不通過 → 不採用推論型 sensor，live 只測計算型部分（STOP 檢查＋事實表）。

描述（事後）：
- I0 的替代建議幾乎都是「同一池再搜尋配置」（早停點 12/15），從沒提到 rounding：沒有事實時，評審和協調者有同樣的盲點（協調者的 observation 根本看不到量化器設定）。
- I1 的誤報 22/42 次在 ACCEPT（把「接受第一個候選」讀成結束、要它先繼續探索）；其餘多是「這個候選的成本表預測比 incumbent 差，不值得 compile／評估」。
- 有事實後，POOR 點的建議 17/17 是 TUNE_QUANTIZER；但在早停點，I1 的 better_action 仍有 16/21 是同一池再搜尋（文字常附帶「或試 ADAROUND」）。
- 同一個 qwen 換成評審身分，就不同意它自己 5/7 次的早停（I0），所以「該不該停」的判斷會受角色框架影響；「試什麼」則需要事實。

### 事實表、STOP 檢查、預算錯誤訊息（同日，使用者同意三項；Prompt `agentic-mpq-roles/0.25`，測試 284 項）

1. 預算不足的拒絕列出每項不夠的資源（`BudgetManager.shortfall`）：「Child request exceeds its parent grant: backend_calls requested 5, remaining 4 (request at most what remains of each resource; the resources not named fit)」；追加、工具扣款、預留同樣。
2. `run_facts`（實驗設定；CNN 由 `run_facts_spec()` 提供）：根任務的 observation（COMPACT 與 FULL）附 `Runtime.run_facts()`：
   - `paths`：新池（PROPOSE_CANDIDATE／QUANTIZE_CANDIDATE）、在現有池再找一個配置。各自需要的工具資源（上限成本＋預留秒數）和步數、是否付得起、差多少。
   - `pools`：每個池的量化器設定、預覽、候選數、驗證數、最佳驗證值。
   - `settings_not_tried`：沒有任何池用過、且有已登錄工具提供的設定值。
   - `validated_vs_incumbent`：配對增益與標準誤數。
3. `stop_review`（需要 run_facts）：有路徑付得起時，第一次 STOP 回 `STOP_REVIEW`（付得起的路徑、沒試過的設定值、最好的已驗證候選），在花掉任何工具預算前再送一次 STOP 才結束；沒有付得起的路徑就直接結束。協調者與單代理 prompt 加一句說明 run_facts 與 STOP_REVIEW；STOP 的 action_guide 也說明。

**qwen live（`attempt.hTqFIB`，Prompt 0.25）**：STOPPED，49 步、1922 秒、$0.030；incumbent validation top-1 **0.723**（loss 1.214）。這是 Agent 第一次自己用 AdaRound，之前 11 次 run 都是 0 次。和規則式 AdaRound 基準（0.728）逐張比：−0.5 pp（0.75 SE）、loss +0.016（1.8 SE），在雜訊內。

過程：
- 第一個 TUNE_QUANTIZER，協調者自己指定「NEAREST、PER_TENSOR、SYMMETRIC、BASELINE_FIXED」。PER_TENSOR 與 SYMMETRIC 都在當時的 settings_not_tried 裡。結果預覽每張 10825（預設約 542）→ top-1 **0.023** → ACCEPT。
- 接著在同一池又搜尋兩次（0.023、0.019，配對差 0 / −0.4 pp），白花 2 次完整評估。FP32 參考 0.733 就在 objective.reference，協調者沒有因此換量化器。
- 第三次 RUN_SEARCH 要 5 次 backend 只剩 4 次，被拒，訊息寫明「backend_calls requested 5, remaining 4」。這次沒有誤讀：下一步是 TUNE_QUANTIZER，理由是「目前池的候選都沒改善，探索沒試過的設定（STOCHASTIC/ADAROUND、PER_CHANNEL…）」，推理中引用了 run_facts。
- Quantization Policy 用 QUANTIZE_CANDIDATE ADAROUND（權重 int4／6／8，per-channel，affine 基線 range），預覽每張 173 → 0.723 → ACCEPT。再搜一次同一池得 0.724（+0.1 pp，0.28 SE，不接受）。
- STOP 時 backend 已用完（8/8），沒有付得起的路徑 → 直接結束，這次沒有觸發 STOP_REVIEW（停得合理）。
- 被拒 4 次：3 次格式錯誤，1 次是上述預算不足。

觀察：
- 事實表讓「沒試過的設定」可見，這次才有 AdaRound。
- 但開局時所有值都「沒試過」，協調者照單選了 PER_TENSOR／SYMMETRIC 這種很差的組合。
- 0.023 這種災難結果沒有讓它馬上換量化器。
- 單次 run，qwen 變異大。

### 開局基準池、事實表標出預設值（同日，使用者同意 1 和 2；Prompt `agentic-mpq-roles/0.26`，測試 285 項）

1. `auto_baseline_pool`（CNN 預設開）：run 開始時，在 DIAGNOSE_RISK 之後，Runtime 用預設量化器建池（PROPOSE_CANDIDATE 不帶參數）並自動預覽，計入總預算。它出現在 `run_facts.baseline_pool`，各池清單中標 `baseline`。
2. `run_facts.settings`：每個設定列出 `default`（不指定時的值）、`used`、`not_tried`，取代原本的 `settings_not_tried`；說明文字註明「沒試過不是建議」。STOP_REVIEW 的訊息照舊列出沒試過的值。prompt 的 run_facts 說明縮短：原文讓一個 40k 請求上限的歷史測試超出上限。

**qwen live（`attempt.0ovTrb`，Prompt 0.26）**：STOPPED，38 步、1634 秒、$0.024；incumbent validation top-1 **0.705**（預設量化器）。

過程：
- 開局有了基準池（預覽每張 542），協調者**完全沒有委派 TUNE_QUANTIZER**，直接 RUN_SEARCH → 0.705 → ACCEPT。
- 之後 6 次完整評估全花在同一池的配置變化上：0.703、0.709、0.698、0.701、0.699，相對 incumbent 都在雜訊內。Search 子任務兩次用 PROPOSE_VALIDATION_CANDIDATES（每次 5 次 backend），把 backend 呼叫用完。
- 推理中 6 次（t04、t07、t09、t10、t11、t12）提到「可以用 TUNE_QUANTIZER 試 STOCHASTIC／ADAROUND」，也知道「沒有候選超過雜訊」，但每次都選了較便宜的配置搜尋。
- STOP 時完整評估已用完，沒有付得起的路徑，所以沒有觸發 STOP_REVIEW。
- 被拒 2 次，都是格式錯誤。

觀察：
- 事實已經看得到，AdaRound 也被提到了，但偏好仍停在便宜、熟悉的配置搜尋。
- 基準池拿掉了「開局選量化器」這一步。
- 和 0.25 的 hTqFIB（0.723）各只跑一次，qwen 變異大，不能歸因於這次的改動。

### 預覽參考值、重複搜尋檢查（同日，使用者同意 1 和 2；Prompt `agentic-mpq-roles/0.27`，測試 286 項）

1. 拿掉 `auto_baseline_pool`，改成 `preview_reference`：context 的 `default_preview.json` 存預設量化器在 knee 的預覽值（每張 542.17，取自 attempt.0ovTrb 的 Runtime 預覽；檢查模型、calibration、ranges、預設格式和上限）。它顯示在 `run_facts.preview_reference`，不建池。
2. `search_review`：一個 RUN_SEARCH 指定的池若已有 ≥2 個驗證過的配置，相對 incumbent 都在雜訊內，而且換量化器的路付得起，第一次回 `SEARCH_REVIEW`（各池紀錄、付得起的路、沒試過的設定值）；同一委派再送一次才照做。

**qwen live（`attempt.A7VjQB`，Prompt 0.27）：中斷，沒有結果。** 22:19 前一個 Claude Code session 結束，背景程序被終止；當時第 23 步，Quantization Policy 正在跑 QUANTIZE_CANDIDATE ADAROUND。state 停在 ACTIVE，pending_action 是這個 QUANTIZE_CANDIDATE。

中斷前的過程：
- 第一個 TUNE_QUANTIZER：Quantization Policy 建了預設池（預覽每張 542）和 STOCHASTIC 池（1047），用預設池 → 0.705 → ACCEPT。
- 接著協調者送 STOP，**STOP_REVIEW 觸發**（三條路都付得起，列出沒試過的 ADAROUND 等），協調者沒有停。
- 協調者先在同一池再搜一次 → 0.703（配對 −0.2 pp，在雜訊內）。這時池裡只有 2 個驗證過的配置，重複搜尋檢查還沒有機會觸發。
- 之後協調者自己委派 TUNE_QUANTIZER，Quantization Policy 選了 ADAROUND，此時中斷。

**qwen live 重跑（`attempt.5z9gae`，Prompt 0.27）：BACKEND_FAILED，沒有跑完。** 第 29 步時，Evaluation 子任務的一次 OpenRouter 請求傳輸失敗。`max_attempts` 是 1，沒有重試，run 因此終止。到那時 incumbent validation top-1 0.705，約 17 分鐘、$0.016。

中斷前的過程：
- TUNE_QUANTIZER 只建了預設池（預覽每張 542），→ 0.705 → ACCEPT。
- 協調者委派一次 RUN_SEARCH，Search 用 PROPOSE_VALIDATION_CANDIDATES 一次產生 3 個配置，協調者逐一 compile、評估：0.703、0.709、0.698，都在雜訊內。之後沒有再委派 RUN_SEARCH，所以重複搜尋檢查沒有機會觸發；也沒有送 STOP。
- 第 27 步協調者委派 TUNE_QUANTIZER，理由是「目前最好的增益在雜訊內，試 STOCHASTIC／ADAROUND」，卻以 BUDGET_INSUFFICIENT 被拒：它要求一份 preview，requested_budget 沒有 backend_calls，而 `_check_grant_produces` 只把 PREVIEW_POOL 當成 preview 的產出工具。開啟 auto_preview_pools 時，PROPOSE_CANDIDATE／QUANTIZE_CANDIDATE 建池就會自動預覽，而且費用由整體預算支付，所以這個拒絕是**框架的錯**。A7VjQB 第 1 步也是同一個錯。協調者被拒後轉去評估第三個配置，接著就發生傳輸失敗。

### 預覽預算檢查修正、傳輸失敗重試（同日，使用者同意；測試 288 項，Prompt 仍 0.27）

1. `_producers`（preview）：開啟 `auto_preview_pools` 時，PROPOSE_CANDIDATE／QUANTIZE_CANDIDATE 也算 preview 的產出工具（建池由 Runtime 預覽，先扣整體預算），所以要求預覽的 TUNE_QUANTIZER 不必分 backend 呼叫給子任務。
2. 後端 `retry_policy.retry_transport_failures`（預設 false，原有「逾時不重試」測試保留）：設為 true 時，傳輸失敗在 `max_attempts` 內等 `backoff × 次數` 後重送；失敗那次標為 PENDING_RECONCILIATION，仍以預留上限計費。ResNet18 live 設定改為 `max_attempts` 2、retry 開。

**qwen live（`attempt.ArZ5vP`）**：STOPPED，48 步、1422 秒、$0.031；incumbent validation top-1 **0.705**（預設量化器）。這次沒有傳輸失敗，重試沒有用到。

過程：
- 開局協調者要求比較多個量化器。Quantization Policy 建了預設（每張 542）、MINMAX（604）、KL（550）三個池，都是 NEAREST rounding 的 range 變化；三池自動預覽用了 3 次 backend。預覽比較有作用：先搜預設池 → 0.705 → ACCEPT。
- 之後在 KL 池搜兩次（0.706、0.697）、預設池再搜一次，全在雜訊內，每次搜尋用 1 次 backend。
- **重複搜尋檢查一次都沒觸發**：協調者在兩個池之間輪流搜，每個池最多只有 2 個驗證過的配置；送出搜尋時，目標池的已驗證數都不到門檻。
- 第 14 回合送 STOP，**STOP_REVIEW 觸發**。但當時只剩「現有池再找一個配置」付得起，換量化器的路已經差 1 次 backend。協調者看了沒有停，又搜一次 → 0.703。
- backend 用完後它委派 TUNE_QUANTIZER 試 STOCHASTIC，池建得出來但沒有 backend 可預覽，也無法搜尋，最後 STOP。
- 結束時完整評估還剩 2 次，backend 已用完（3 次預覽 + 5 次搜尋）。
- 推理中提到 ADAROUND，但只在 STOP 前，那時已經付不起。在付得起換量化器的那段時間（前 13 回合），它選了 4 次配置搜尋。

觀察：
- 預覽預算錯誤沒有再出現。
- 協調者把搜尋分散到不同池，繞過了「同一池 ≥2 個」的條件，所以重複搜尋檢查沒有作用。
- backend 呼叫是真正的瓶頸。
- 0.25–0.27 共 5 次 run（2 次中斷），只有 1 次試了 AdaRound。每次 run 之後改一次框架，判斷容易被 qwen 的變異帶著走。

### 重複搜尋檢查改看整個 run（同日，使用者同意；Prompt `agentic-mpq-roles/0.28`，測試 288 項）＋ 同版本連跑 3 次

`search_review` 的條件從「同一池 ≥2 個」改成三個條件同時成立：
- RUN_SEARCH 指定的池都已有驗證過的配置
- 整個 run 至少 2 個驗證過的配置，相對 incumbent 都沒超過雜訊
- 換量化器的路付得起

還沒驗證過的池不檢查。prompt 的 run_facts 說明再縮短：原文讓 40k 請求上限的歷史測試超出上限。3 次 run 用 setsid 放在獨立程序依序跑（不受 Claude Code session 結束影響）。

| run | validation top-1（loss） | vs 規則式 AdaRound 0.728（配對） | AdaRound 池 | 重複搜尋檢查 | STOP 檢查 | 步數 | 費用 |
|---|---|---|---|---|---|---|---|
| bFFmW9 | **0.727**（1.212） | −0.1 pp（0.16 SE）；loss +0.014（1.6 SE） | 建了（BASELINE／AFFINE，預覽 180），用上 | 0 | 0 | 39 | $0.024 |
| 8dNX3h | 0.707（1.275） | −2.1 pp（2.4 SE）；loss +0.077（4.3 SE） | 建了（PERCENTILE／SYMMETRIC，489），沒搜：同批的 MSE 池預覽 448 較低 | 0 | 0 | 53 | $0.036 |
| y04K08 | **0.724**（1.213） | −0.4 pp（0.56 SE）；loss +0.015（1.6 SE） | 第二次檢查後建了（BASELINE／SYMMETRIC，202），用上 | **2**（兩次之後都改委派 TUNE_QUANTIZER） | 0 | 55 | $0.035 |

說明：
- **bFFmW9**：開局用預覽淘汰了 PER_TENSOR 池（10832）。ACCEPT 0.705 後直接 TUNE_QUANTIZER → AdaRound → 0.727。最後一次 RUN_SEARCH 漏了 target_scope_ref，送出 `targets []` 等於 0 個 site；Runtime 照收，Search 子任務的 SOLVE_MILP 因 TARGET_OUT_OF_SCOPE 被拒，最後 LLM 額度用完（修正提案待使用者同意）。
- **8dNX3h**：14 次 INVALID_ARTIFACT 拒絕。協調者把 evidence_index 的名稱（`task_result:task:...`）放進 evidence_refs，而這裡要的是 sha256 ref；錯誤訊息沒說要什麼，它就一直重送。開局兩個 symmetric activation 池都比預設差；第二次 TUNE_QUANTIZER 建了 AdaRound＋PERCENTILE＋SYMMETRIC（489）和 MSE 池（448），協調者依預覽選了 MSE → 0.705。
- **y04K08**：SEARCH_REVIEW 在第 25 步觸發 → TUNE_QUANTIZER 建了 STOCHASTIC 池（996，比預設差，仍被搜了：新池不檢查）→ 0.663；第 42 步再觸發 → TUNE_QUANTIZER → ADAROUND（202）→ 0.724 → ACCEPT → STOP。
- 三次 STOP 時 backend 呼叫都已用完，所以 STOP 檢查都沒觸發。

比較：0.17–0.24 的 11 次 run 沒有一次建過 AdaRound 池；0.25–0.27 的 5 次中 1 次；這版 3 次都建了，其中 2 次用上，結果和規則式 AdaRound 在雜訊內。

### 委派 targets 檢查 ＋ evidence_refs 名稱（2026-11-25，使用者同意；prompt 文字不變，仍為 0.28，測試 290 項）＋ 再連跑 3 次

修正：
- `_check_delegated_targets`：要候選配置的委派，targets 必須涵蓋全部 21 個 allocation site；要池、成本表或模型的委派，targets 不能是空的。否則當場以 INVALID_TARGET 拒絕，不分出預算，訊息說明 `targets []` 要搭配 `target_scope_ref` 才代表整個範圍。
- `_evidence_refs`：evidence_refs 填 evidence_index 名稱時換成該項的 ref；不是已存成果時，拒絕訊息說明可填什麼。

| run | validation top-1（loss） | vs 規則式 AdaRound 0.728（配對） | AdaRound 池 | 重複搜尋檢查 | STOP 檢查 | 步數 | 費用 |
|---|---|---|---|---|---|---|---|
| MI1fPh | 0.705（1.269） | −2.3 pp（2.74 SE） | STOP 檢查後才建，和 PER_TENSOR＋PERCENTILE＋SYMMETRIC 綁在一起（預覽 1822，比預設 542 差），沒搜 | 0 | **1**（之後改委派 TUNE_QUANTIZER） | 36 | $0.023 |
| BXY0ee | 0.705（1.269）；**量到最好 0.721 兩次，沒被接受** | 最終 −2.3 pp（2.74 SE）；0.721 那兩個 −0.7 pp（0.9 SE） | 建了（MINMAX／SYMMETRIC，預覽 371）→ 0.721、0.721 | **2**（第一次改 TUNE_QUANTIZER，第二次重送原搜尋） | 0 | 55 | $0.036 |
| rcxHz0 | **0.720**（1.215） | −0.8 pp（1.21 SE）；loss +0.018（1.9 SE） | 開局就和 NEAREST 一起建（預覽 159 vs 309），第一個候選就用上 | 1（之後 TUNE_QUANTIZER，PER_TENSOR 池 5348） | **1**（協調者立刻重送 STOP；還剩 2 次 backend） | 31 | $0.019 |

修正的效果：
- 3 次 run 都沒有空 targets 的委派，所以 targets 檢查沒被觸發，無法驗證，也沒有副作用。
- INVALID_ARTIFACT 0 次（上一批 8dNX3h 14 次）。看到的 evidence_refs 都是 `[]`，所以無法確定是名稱換 ref 的功勞。

新發現：
1. **接受門檻真的造成損失**：BXY0ee 兩個 AdaRound 配置都是 0.721，比 incumbent 0.705 多 +1.6 pp，但配對只有 1.89／1.86 SE（loss 1.36／1.61 SE），未達 2 SE，協調者沒送 ACCEPT，最後回報 0.705。0.28 共 6 次 run 中，放寬門檻只會改變這一次的結果（其他 run 沒有點估計高於最終 incumbent 的配置）。
2. **子任務送 `target_scope_ref: ""`**：意思是「不用範圍、用明確的 targets」，卻被以 ACTION_INVALID 拒絕。0.28 的 6 次 run 共 7 次。BXY0ee 第 28 步，Quantization Policy 第二次送的 OS_PLUS 已經正確排除 conv1，只因這個空字串被拒，子任務接著 LLM 額度用完；rcxHz0 第 29 步，RETURN 也因此被拒。
3. **把好幾個沒試過的設定綁進同一個池**：MI1fPh 和 8dNX3h 都把 AdaRound 跟 PER_TENSOR／PERCENTILE／SYMMETRIC 綁在一起，預覽變差，AdaRound 就沒被搜（6 次中 2 次）。run_facts 列出的「沒試過的值」被當成要一起試的清單。
4. OS_PLUS 拿整個範圍時，因為 conv1 讀的是影像而被拒（BXY0ee 3 次），訊息沒說要排除哪個 site。
5. 協調者送 REQUEST_FULL_EVAL 時沒放 task_request，6 次 run 共 8 次，每次浪費 1 步。

0.28 的 6 次 run 合計：
- 每次都建了 AdaRound 池。
- 最終結果 ≥0.72 的有 3 次（0.727、0.724、0.720）；BXY0ee 量到 0.721，但沒被接受。
- 綁設定的 2 次和 BXY0ee 停在 0.705–0.707。
- 平均 0.715，規則式為 0.728。
- 注意：比較用的 validation 也是選擇 split，挑多個候選中最好的會稍微偏向 agent。

### 接受門檻 1 SE、空 scope ref 視同沒填、OS+ 訊息（2026-11-25，使用者同意；prompt `agentic-mpq-roles/0.29`，測試 291 項）＋ 連跑 3 次

修正：
- ACCEPT 門檻改為配對增益 > `accept_min_paired_sigmas`（1）個 SE；`beyond_noise`、run_facts、search_review 改用 `noise_paired_sigmas`（2）。
- `target_scope_ref` 為 `""` 或 null 時視同沒填（backend 解析、Runtime 展開、合約檢查）。
- OS_PLUS 遇到 conv1 時，訊息寫出 site 名稱，並說明要送不含它的明確 targets。

| run | validation top-1（loss） | vs 規則式 AdaRound 0.728（配對） | AdaRound 池 | 重複搜尋檢查 | STOP 檢查 | 步數 | 費用 |
|---|---|---|---|---|---|---|---|
| HYdqWu | 0.705（1.269） | −2.3 pp（2.74 SE） | 和 PER_TENSOR＋SYMMETRIC 綁在一起（預覽 1490，比預設 542 差），沒搜 | 2 | 1（協調者重送 STOP） | 29 | $0.018 |
| YNnamJ | **0.728**（1.228） | **±0 pp**；loss +0.030（2.95 SE） | MINMAX＋SYMMETRIC（預覽 346）→ 0.728 → ACCEPT；再搜一次 0.729，ACCEPT 以 0.19 SE 被拒 | 1（之後改委派 TUNE_QUANTIZER） | 0 | 45 | $0.028 |
| TLKNKb | 0.705（1.269） | −2.3 pp（2.74 SE） | 協調者指定 ADAROUND＋PERCENTILE（預覽 677，比 542 差），沒搜 | 0 | 0（backend 已用完） | 42 | $0.027 |

修正的效果：
- 空 scope ref：子任務送了 4 次 `""`／null（HYdqWu 1 次、YNnamJ 3 次），全部照常執行，0 次拒絕。上一批 6 次 run 被拒 7 次。
- 接受門檻：YNnamJ 從 0.705 換到 0.728 是 +2.3 pp（2.63 SE），舊門檻也會接受；之後 0.729（0.19 SE）仍被拒。這 3 次沒有落在 1～2 SE 之間的情況，所以新門檻沒有改變結果。
- OS+ 訊息：3 次都沒用 OS_PLUS，無法驗證。
- 仍有的小浪費：
  - 協調者的 REQUEST_FULL_EVAL 沒放 task_request，3 次。
  - YNnamJ 第 14 步把 sha256 截斷了，INVALID_ARTIFACT 1 次；新訊息出現後，協調者改送 RUN_SEARCH，AdaRound 晚了一輪。

**0.28／0.29 共 9 次 run 的分界**：
- 9 次都建了 AdaRound 池。
- **AdaRound 池有被搜尋並驗證的 5 次**（bFFmW9、y04K08、BXY0ee、rcxHz0、YNnamJ），都量到 ≥0.72（0.720–0.728）；BXY0ee 是在舊門檻下沒被接受。
- **AdaRound 和其他設定綁在一起、預覽比預設差的 4 次**（8dNX3h：PERCENTILE＋SYM；MI1fPh：PER_TENSOR＋PERCENTILE＋SYM；HYdqWu：PER_TENSOR＋SYM；TLKNKb：PERCENTILE），全部停在 0.705–0.707。
- 單獨的 AdaRound 預覽約 159–202（BASELINE／AFFINE），綁進去的設定把它拉到 489–1822。
- 剩下的落差幾乎全來自這一種失敗：預覽只能看整個池，看不出是哪個設定讓它變差。

### 預覽設定比較 `changes_vs`、一次改一個設定的原則（2026-11-25，使用者同意；prompt `agentic-mpq-roles/0.30`，測試 292 項）＋ 連跑 3 次

修正：
- 每次登錄預覽時，Runtime 列出這個池相對於「之前預覽最好的池」（沒有的話就是實驗預設量化器，預覽 542）改了哪些設定、各從什麼改成什麼。一次改了多個設定時，附註「單一池的預覽分不出是哪個改動造成的」；只改一個時，附註差異就是那個設定的效果。run_facts 的每個池也列出 `changes_vs`。
- 一次只改一個設定的原則（ONE_CHANGE_PRINCIPLE）：放進 Quantization Policy 的角色說明，以及協調者 TUNE_QUANTIZER 委派的說明。

| run | validation top-1（loss） | vs 規則式 AdaRound 0.728（配對） | AdaRound 池 | STOP 檢查 | 步數 | 費用 |
|---|---|---|---|---|---|---|
| 0tafGk | 0.723（1.214） | −0.5 pp（0.75 SE）；loss +0.016（1.76 SE） | 單獨改 rounding（預覽 173，預設 542）→ 搜 → 0.723 → ACCEPT | 1（協調者重送 STOP） | 20 | $0.012 |
| vbTZfr | 0.681（1.391） | **−4.7 pp（4.73 SE）**；loss +0.193（8.9 SE） | 第一個 AdaRound 池只放 int5/6/8，**在上限下無解**；最後的 int4/6 AdaRound 池（預覽 175）沒有 backend 額度可搜 | 0 | 28 | $0.018 |
| 96uS6G | 0.720（1.205） | −0.8 pp（1.23 SE）；loss +0.007（1.2 SE） | STOP 檢查後單獨改 rounding（預覽 130）→ 0.720 → ACCEPT（從 0.703：+1.7 pp，1.97 SE）；之後 AdaRound＋MSE 只改一個設定（預覽 126，新的最佳），沒有 backend 額度可搜 | 1（促成 AdaRound） | 34 | $0.020 |

修正的效果：
- **綁設定的失敗消失了**：3 次都沒有把 AdaRound 和 PERCENTILE／PER_TENSOR／SYMMETRIC 綁在一起（上一批 9 次中 4 次）。
- 附註之後的動作：96uS6G 兩次都在「改了多個設定」的附註之後只改一個（第 17 步，理由寫「isolate the impact」；第 32 步寫「Isolating MSE…standalone impact」）；0tafGk 一次沒照做（2 個改動之後又改 4 個）。
- **PROPOSE_CANDIDATE 只能 NEAREST**：在 AdaRound 已經是最佳池之後，用 PROPOSE_CANDIDATE 試其他設定，rounding 會被默默改回 NEAREST（0tafGk 第 16 步、96uS6G 第 31 步）。Quantization Policy 本意是只改一個，附註正確標成 2～3 個改動，但沒說要改用 QUANTIZE_CANDIDATE。
- **新的失敗（vbTZfr）**：
  - risk diagnosis 說 int4 權重誤差大，Quantization Policy 就把 AdaRound 池的權重格式定成 int5/6/8。
  - 這樣全部取最小格式時，size 也要 103%、BOPs 要 104% 的上限，所以無解；int6/7/8 和 int6/8 則是 122%。
  - 預覽訊息只寫「MILP status INFEASIBLE」，Quantization Policy 猜成「選項太多」，又建了 2 個一樣無解的池，最後才改成 int4/int8（預覽 810，比預設差）。協調者只能搜這個池，結果是 0.681。
  - 第二輪協調者在 objective 裡寫了「int5/int6 formats」，Quantization Policy 又先建了一個 int5/6 的 AdaRound 池（無解，浪費 240 秒），才建 int4/6（預覽 175），這時 backend 已經用完。
  - 這是前 12 次 run 中第一次出現 NO_FEASIBLE_ALLOCATION（0.28–0.29 的 9 次都是 0）。
- 仍有的小浪費：
  - 協調者委派時沒放 task_request，2 次。
  - STOCHASTIC 帶了 calibration_samples，2 次。
  - evidence_refs／reason_codes 送空字串，3 次。
  - RETURN 引用了沒登錄的 preview ref，1 次。
  - READ_CONTEXT 送 [] 當 target，1 次。

**0.28–0.30 共 12 次 run 的分界**：
- AdaRound 池（只改 rounding，或另加 MINMAX＋SYM）有被搜尋並驗證的 7 次，都 ≥0.72（0.720–0.728）。
- 綁進其他設定、預覽比預設差的 4 次，停在 0.705–0.707（都在 0.30 之前）。
- vbTZfr 0.681：格式組合在上限下無解。

### 登錄池前的可行性檢查、rounding 被改回預設的附註（2026-11-25，使用者同意；prompt `agentic-mpq-roles/0.31`，測試 294 項）＋ 連跑 3 次

修正：
- PROPOSE_CANDIDATE／QUANTIZE_CANDIDATE 的 precheck：每個 site 都取最小候選時，若 size 或 BOPs 仍超過硬上限，就以 `NO_FEASIBLE_ALLOCATION` 退回。不執行任何量化器工作（包括 AdaRound），也不扣額度。訊息列出各上限的最低占比，以及加入哪些較小的格式能達標（ADAROUND／STOCHASTIC 不列 posit）。
  - 拿 vbTZfr 的請求離線重放：3 個無解請求全部被擋下，都附上「adding int4 lowers it to size_bytes 84%, bops 85%」；可行的池照常通過。
- `changes_vs` 附註：若某個設定只能由特定工具設定（`requires_tool`），而新池把它改回預設值，附註會說明要保留它，池必須由哪個工具建立。

| run | validation top-1（loss） | vs 規則式 AdaRound 0.728（配對） | AdaRound 池 | 步數 | 費用 |
|---|---|---|---|---|---|
| SfcDuF | 0.723（1.214） | −0.5 pp（0.75 SE）；loss +0.016（1.76 SE） | 單獨改 rounding（173）→ 0.723 → ACCEPT。之後 AdaRound＋MSE 只改一個設定（165）→ 0.712，比 incumbent 低（−1.1 pp，1.76 SE），沒接受 | 28 | $0.017 |
| naSMXx | 0.721（1.243） | −0.7 pp（0.93 SE）；loss +0.046（3.97 SE） | 先搜預設池得 0.705；協調者指定「ADAROUND 和 MINMAX」，QP 再加上 SYMMETRIC（3 個改動，371，比預設好但比單獨 AdaRound 差）→ 0.721，ACCEPT（+1.6 pp，1.89 SE，舊的 2 SE 門檻不會接受）。從頭到尾沒試過單獨 AdaRound | 41 | $0.026 |
| 51kxiz | **0.730**（1.203） | **+0.2 pp（0.31 SE）；loss +0.006（0.62 SE）**，和規則式一樣 | 單獨改 rounding（176）→ 0.730 → ACCEPT → STOP 檢查 → STOP | 16 | $0.009 |

修正的效果：
- 可行性檢查：3 次都沒有提出無解的格式組合，live 沒有觸發，只有離線重放的驗證。
- rounding 附註：出現 1 次（51kxiz 第 5 步，MINMAX 用 PROPOSE_CANDIDATE 建池，rounding 掉回 NEAREST）。但那個子任務的 LLM 額度隨即用完，看不到 QP 的反應。SfcDuF 在 AdaRound 之後建的 3 個池都用 QUANTIZE_CANDIDATE，那之前沒有出現過這個附註。
- 一次改一個：
  - SfcDuF：協調者要求「STOCHASTIC 和 MSE／KL」，QP 先做了 2 個雙改動的池，再做 AdaRound＋MSE 單一改動，理由寫「isolate」。
  - naSMXx：綁設定的池預覽比預設好，附註寫「better…分不出原因」，QP 直接 RETURN，沒有再隔離。
- 1 SE 接受門檻：這批第一次真正決定了結果（naSMXx 1.89 SE）。
- 仍有的小浪費：
  - 協調者委派時沒放 task_request，2 次。
  - STOCHASTIC 帶了 calibration_samples，1 次。
  - OS+ 包含 conv1 被拒 1 次；新訊息出現了，但 QP 額度隨即用完。
  - RUN_SEARCH 要的 backend 超過剩餘量，1 次。
  - 空的 submit_action，1 次。
  - Evaluation 的 RETURN 欄位錯誤，1 次。

**0.28–0.31 共 15 次 run 的分界**：
- AdaRound 池有被搜尋並驗證的 10 次，全部 ≥0.72（0.720–0.730）。
- 和 PERCENTILE／PER_TENSOR／SYM 綁在一起、預覽比預設差的 4 次，停在 0.705–0.707（都在 0.30 之前）。
- 格式無解 1 次（0.681，在 0.31 之前）。
- 0.31 三次平均 0.725（規則式 0.728）；0.30 平均 0.708。
- 剩下的落差：AdaRound 只出現在綁設定的池裡，且那個池預覽比預設好時，沒有人回頭單獨試 AdaRound（naSMXx 0.721，YNnamJ 0.728 也是同一型）。

### test split 最終比較：規則式 AdaRound vs 0.31 的 3 次（2026-11-25，使用者選「先停在這裡」）

每個 run 的 incumbent 在 held-out test（2572 張）上各評估一次（`evaluate-test`），以 per_image 配對比較。

| run | test top-1（loss） | vs 規則式（配對） | validation | 量化器／格式 |
|---|---|---|---|---|
| 規則式 AdaRound（cnn_rule_preview_20261124） | **0.6925**（1.298） | — | 0.728 | ADAROUND 1024 張，BASELINE／AFFINE，int4–int8（int5 9 個、int4 5 個） |
| SfcDuF | 0.6843（1.307） | −0.82 pp（1.99 SE）；loss +0.009（1.49 SE） | 0.723 | ADAROUND 256 張，int4/6/8 |
| naSMXx | 0.6761（1.325） | −1.63 pp（3.29 SE）；loss +0.027（3.23 SE） | 0.721 | ADAROUND 256 張＋MINMAX＋SYMMETRIC，int4/6/8 |
| 51kxiz | 0.6870（1.303） | −0.54 pp（1.29 SE）；loss +0.005（0.83 SE） | 0.730 | ADAROUND 512 張，int4/6/8 |
| 3 次平均 | 0.6825 | −1.00 pp（2.75 SE）；loss +0.014（2.42 SE） | 0.725 | |

test 上的參考點（同一 knee 上限，基線報告）：FP32 0.696、INT8 0.694、BC knee 0.667。

- 3 次 agent 都比 BC knee 基線高 0.9–2.0 pp（非配對）；規則式 AdaRound 高 2.6 pp，接近 INT8。
- validation 上和規則式只差 −0.3 pp（平均），test 上差 −1.0 pp。validation 同時是選擇 split，會偏向 agent。
- 規則式的配置在兩點上和 agent 不同（目前沒拆開是哪一點造成差異）：
  1. 完整的 int4–int8 格式（9 個 site 用 int5）；agent 都用預設的 int4/6/8。
  2. AdaRound 用 1024 張校正影像（預設值）；agent 明確選了 256 或 512 張。
     - 這不省時間：256 張 238 秒，1024 張 245 秒（同為 int4/6 兩個格式）。
     - `changes_vs` 不追蹤 calibration_samples，所以 SfcDuF 的「AdaRound＋MSE 只改一個設定」其實也把 256 改成了 1024。

### 2026-11-25 由 Agent 選擇 Posit 家族的位數與 es（已實作；CNN 已開放，LM／MoE 仍是原本的清單）

Quantization Policy 可以為權重和 activation 各自選擇 `p<N>e<ES>` 的總位數 `N` 與指數位數參數 `ES`。例如 `p4e0`、`p4e1`、`p4e2`、`p4e3` 都占 4 bits，但可表示的數值不同，因此是四個候選。Runtime 向 Agent 提供目前模型與後端能執行的組合、各組合可用的評分方式及已試過的格式。Agent 決定本輪比較哪些候選，Search 再依大小與 BOPs 上限逐層分配。

- 原生建置腳本列出 47 個 `(N, ES)` 組合。4、5、6、7、9 bits 列有 `es=0～3`，8、10～16、32 bits 列有 `es=0～2`。這是盤點各模型後端的起點。ResNet18 的 agent 工具目前只開放 Posit 權重 `p4e1/p6e1/p8e1` 和 activation `p8e1`。[原生格式清單](../../src/bash/build_model11_sos.sh#L605) · [CNN 工具清單](../agentic_mpq/src/agentic_mpq/cnn_tools.py#L43)
- 用現有 `onnx-mlir-opt` 對 2×2 MatMul 分別指定 `w=p4e1` 和 `w=p4e2`。實際送進 MatMul 的權重中，`0.75` 在前者變成 `1.0`，後者發出 `leaving weight untouched` 警告並保留 `0.75`。指定 `a=p4e2` 會產生 `!posit.type<4, 2>` 轉換。這次只驗證到 mixed-precision pass，完整連結、推論及模型品質仍待驗證。[MatMul 範例](../../test/mlir/conversion/onnx_to_mixed_precision/weight_posit.mlir#L14) · [權重查表實作](../../src/Dialect/Posit/PositLut.cpp#L126)
- 實作時讓候選清單、參考量化器、成本表和編譯端都保留完整 `(N, ES)`。新增格式時，分別驗證權重和 activation 的實際結果與 Universal `posit<N,ES>` 一致，並走通該後端的評分及推論路徑。優先用相同位數、不同 `es` 的案例檢查兩者確實能各自估分與選取。寬位數的權重可採直接轉換，避免建立隨 `2^N` 增長的完整查表。[現有參考量化器](../mixed_precision/eval_random_mixed_precision.py#L539)

#### 實作（2026-11-25）

原生端（onnx-mlir，已重建）：
- `PositLut`：原生清單的 47 個 `(N, ES)` 都可以用。N ≤ 8 的 19 個格式建 rounding 表，每個 es 都有；較寬的格式由 Universal 逐元素直接轉換（`fakeQuantPositDirect`），不建隨 2^N 增長的表。另新增 `isNativePositFormat`。[PositLut.cpp](../../src/Dialect/Posit/PositLut.cpp)
- pass 的權重路徑：有表用表，否則直接轉換；不在原生清單的格式（例如 p8e3）照舊發出 warning、保留原權重。activation：N ≤ 8 用 `posit.round_f32`（內嵌查表，帶格式自己的 es），較寬的走 posit runtime 的 `from_f32／to_f32`。[ONNXToMixedPrecision.cpp](../../src/Conversion/ONNXToMixedPrecision/ONNXToMixedPrecision.cpp)
- 新的 lit 測試 [posit_es_grid.mlir](../../test/mlir/conversion/onnx_to_mixed_precision/posit_es_grid.mlir)：
  - 涵蓋 p4e0／p4e2／p4e3／p16e1／p32e2 的權重、p4e2／p4e0／p16e1 的 activation，以及 p8e3 被拒；期望值由 Universal 產生。
  - 0.75 在 p4e0 保持 0.75、在 p4e2 變成 1；5 在 p4e3 變成 16。
  - 原有 21 個 mixed-precision lit 測試全過。

參考量化器與 runtime（mixed_precision）：
- `eval_random_mixed_precision`：
  - 新增 `NATIVE_POSIT_FORMATS`（47 個）與 `posit_spec`。
  - `PositOracle` 改成每個格式各自編譯並快取，另有 `values`，可列出 ≤16 bits 格式的所有值。
  - `build_posit_runtime(formats=…)` 不給 formats 時，仍是原本的 p4e1+p6e1+p8e1 物件。
  - `posit_runtime_formats` 列出超過 8 bits、需要 runtime 的 activation 格式。
  - `build_so(pass_env=…)`。
- `run_native_bc_pipeline.stats_build`：errors 模式遇到超過 8 bits 的 posit activation 時，連結對應的 posit runtime。
- `qwen3_swiglu_common.PositLut`：直接列舉格式的值，不再用取樣探測。≤16 bits 的 44 個格式和 Universal 逐位元一致；p4e1／p6e1／p8e1 的表和舊方法完全相同。
- 新的 [run_posit_grid_check.py](../mixed_precision/run_posit_grid_check.py)，結果在 `runs/posit_grid_check_20261125`：
  - 47 個格式各編譯一個 MatMul（權重）和一個 Relu（activation）模型，實際推論後和 Universal 逐位元比對。
  - 47／47 全部一致：權重、≤8 bits 的查表與 runtime 兩條 activation 路徑、以及更寬格式的 runtime 路徑。
  - 每個位數下，不同 es 的量化權重都不相同。
- 驗證時發現：舊的 posit runtime 路徑本身沒問題。我一度看到 runtime 路徑輸出 0，原因是測試輸入多了一維（[N,1,K]）；查表路徑剛好不受影響。

agentic_mpq（prompt 0.32，測試 296 項）：
- 新模組 `formats.py`：格式表、`posit_spec`、`grid_text`（例如「p4e0-3, …, p8e0-2」）。`common_tools` 與 `mpq_worker` 改用完整清單；CNN 編譯時，超過 8 bits 的 activation 會連結對應的 posit runtime。
- CNN 工具：
  - 權重與 activation 都開放 47 個 posit；工具說明和錯誤訊息以格網描述。
  - 同位數、不同 es 是不同的候選：size 和 BOPs 相同，成本各自計算。
  - 可行性檢查的提示改成按位數分組，例如「adding a 4-bit format (int4, p4e0-3)」。
  - posit 權重的量化器標籤改為 `UNSCALED_POSIT_N_ES_NEAREST`。
- `number_formats`（Runtime 的事實，協調者與 Quantization Policy 可見）：
  - 能執行的格式：INT 清單與 posit 格網。
  - 各評分工具能估哪一類格式，只列本實驗有註冊的工具：
    - posit 權重：SQNR／BC／OUTPUT_KL／RECON_MSE／PREVIEW_POOL。
    - posit activation：只有 BC。
  - 每個已用過的格式：出現在幾個池、被哪些成本表估過。
  - 還沒試過的 posit 格網。
- 新測試：p4e0 和 p4e2 搭配 p8e0／p8e2 activation 時：
  - 分別估分；
  - MILP 在 n1 選 p4e0、在 n2 選 p4e2；
  - 編譯時收到各自的格式；
  - 非原生格式被拒，訊息用格網描述。
- LM／MoE 工具：格式位元表改為共用，但提供給 agent 的 posit 清單維持原樣（LM 只有 p8e1 activation，MoE 有 p6e1／p8e1 權重與 p8e1 activation）。要開放，得先驗證它們各自的評分路徑（torch 查表 ≤16 bits、原生 BC）。

ResNet18 端到端（真實工具、腳本化 proposals、不經 LLM；`agentic_mpq/runs/posit_grid_e2e_resnet18_20261125`，knee 上限）：
- 池 A：權重 int4／p4e0／p4e1／p4e2／int6／int8。
  - 自動預覽的 SQNR 表中，三種 es 各自計分。以 layer3.0.conv2 為例：int4 762、p4e2 13877、p4e1 69030、p4e0 390453（未縮放的 posit 權重比 int4 差很多）。
  - MILP 沒有選 posit，預覽 542.17，和預設相同。
  - 編譯通過，validation 0.705（loss 1.269）。
- 池 B：權重 int4／int6／int8，activation int8／p8e0／p8e2／p16e1。
  - 自動預覽依規則拒絕（posit activation 只能用 BC 估）。
  - USE_BC 的原生 activation 項中，四種 activation 各自計分；p16e1 走 posit runtime 的統計建置。
  - MILP 在 17 個 site 選了 p8e0 activation。
  - 編譯通過，validation 0.702（loss 1.267）。和池 A 配對比較：top-1 −0.3 pp（0.83 SE）、loss −0.003（0.72 SE），都在雜訊內。


### A／B：規則式 AdaRound，activation 固定 A8 vs A6＋A8 聯合搜尋（2026-11-26，使用者指定）

| 組別 | 權重候選 | Activation 候選 |
|---|---|---|
| A｜規則式 AdaRound 基準 | W4–W8 | A8 |
| B｜權重與 activation 聯合搜尋 | W4–W8 | A6、A8 |

- 兩組用同一個規則式命令（2026-11-24 那個）：
  - 預覽 NEAREST／ADAROUND／STOCHASTIC／MSE／PERCENTILE／KL 六種量化器，取 SQNR 預覽最低的池；
  - 在該池的 SQNR 表（10 張校正圖）上跑一次 MILP，然後編譯、validation、ACCEPT；
  - knee 上限。
- B 組只多了 `--rule-activation-formats int6,int8`。這是 RulePolicy／CLI 新增的選項，測試 297 項。
- 兩組各在 test 上評估一次。結果在 `runs/cnn_ab_{A,B}_20261126`。
- 為什麼之前一直固定 A8：
  - 10/29 的 CNN 基線比較只比權重評分方法（HAWQ／HTQ／InfoQ 都只估權重），所以 activation 固定 INT8；
  - agent 的 ResNet18 context（上限、固定 range、參考配置）是從那次 A8 基線建的，工具預設 activation 也是 `[int8]`。

| | A | B | B − A（逐圖配對） |
|---|---|---|---|
| 選中的池（SQNR 預覽） | ADAROUND（134.7） | ADAROUND（123.6，低 8%） | |
| 權重格式 | int4×5、int5×9、int6×3、int8×4 | int4×1、int5×14、int6×4、int8×2 | |
| activation | 全部 A8 | 3 層 A6（layer2.0.conv2、layer3.1.conv1、layer4.0.conv2） | |
| size／BOPs 占上限 | 97.7%／100% | 99.5%／99.96% | |
| validation top-1（loss） | 0.728（1.1977） | 0.718（1.2011） | −1.0 pp（1.83 SE）；loss +0.0035（0.51 SE） |
| test top-1（loss），2572 張 | 0.6925（1.2979） | 0.6893（1.3005） | −0.31 pp（0.86 SE）；loss +0.0026（0.60 SE） |

結果：
- A 組完全重現 11/24：分配相同，validation 和 test 的數字也一樣。這次 6 個量化器都預覽到了（自動預覽省下步數），選中的仍是 ADAROUND。
- B 組把 3 層 activation 降到 A6，省下的 BOPs 拿去提高權重：int4 從 5 層降為 1 層，int5 從 9 層增為 14 層。
  - SQNR 預覽預估損失少 8%，實測卻沒有變好。validation 和 test 的點估計都略差，但都在雜訊內。
  - 在 ResNet18 的 knee 上限下，「降低 activation 位元、換取權重位元」沒有收穫。
  - 10 張校正圖的 SQNR 高估了這個取捨的好處：單點雜訊可加的假設，對 int6 activation 和更高位元權重的組合不準。這一點未驗證。
- 同一天量了 activation 離群程度（DIAGNOSE_RISK）。x 和 y 的「tensor 範圍／中位數 channel 範圍」都在 4.3 以內，沒有離群 channel，所以 OS+ 在 ResNet18 上空間很小，沒有做 B＋OS+。

#### aggressive 點重做 A／B（2026-11-26，使用者指定）

- 命令和 knee 那次相同，只把 `--point` 改成 aggressive。
- aggressive 點的上限：R 0.579，BOPs 6.72e10，size 6.76 MB，都比 knee 低約 7%。
- 結果在 `runs/cnn_ab_{A,B}_aggr_20261126`。

| | A（A8） | B（A6＋A8） | B − A（逐圖配對） |
|---|---|---|---|
| 選中的池（SQNR 預覽） | ADAROUND（205.0） | ADAROUND（174.9，低 15%） | |
| 權重格式 | int4×10、int5×7、int6×2、int8×2 | int4×4、int5×10、int6×4、int8×3 | |
| activation | 全部 A8 | 6 層 A6（layer1.1.conv2、layer2.0.conv2、layer2.1.conv1、layer2.1.conv2、layer3.1.conv1、layer4.0.conv2） | |
| size／BOPs 占上限 | 98.4%／99.9% | 99.9%／99.9% | |
| validation top-1（loss） | 0.717（1.2143） | 0.723（1.2019） | +0.6 pp（0.85 SE）；loss −0.012（1.12 SE） |
| test top-1（loss），2572 張 | 0.6862（1.3072） | 0.6843（1.3107） | −0.19 pp（0.44 SE）；loss +0.0035（0.54 SE） |

結果：
- 上限變緊後，B 組更積極地用 A6：從 knee 的 3 層增為 6 層，int4 權重從 10 層降為 4 層。預覽預估的損失下降也更大，從 knee 的 −8% 變成 −15%。
- 但實測仍沒有差別。validation 點估計略好，test 略差，兩者都在 1.2 SE 以內，方向也不一致。
- 和 knee 相同：在 ResNet18 上，A6 換權重位元的取捨沒有收穫，而 SQNR 預覽持續高估這個取捨的好處。
- 參考：A 組從 knee 換到 aggressive，test −0.62 pp（1.37 SE）。

#### SQNR：onnxruntime 模擬 vs 原生編譯（2026-11-26，使用者要求快速檢查）

- 背景：CNN 的 USE_SQNR／PREVIEW_POOL（以及 OUTPUT_KL、RECON_MSE、ESTIMATE_PAIR、條件 SQNR）都在 onnxruntime 模擬，不走 onnx-mlir。BC、編譯、FULL_EVAL、test 則是原生的。這和 2026-10-08「評分流程要原生」的要求不一致。
- 單層檢查：
  - 範圍：knee 點 B 組選 A6 的 3 層，加上 layer1.0.conv2 和 layer4.1.conv2；組合為 int5+A8、int5+A6、int4+A8、int8+A6；NEAREST per-channel 權重，同樣的 10 張校正圖和 range。
  - 20 項中，原生／onnxruntime 的比值都在 0.998–1.001（FP32 logits 最大差 1.6e-5）。int6 activation 也一致，所以 onnxruntime 不是預覽偏差的來源。
  - 腳本：`scratchpad/sqnr_native_check.py`。
- 可加性檢查（原生，同 10 張校正圖，整個配置一起量化）：

| run | 預測（單層相加，MILP 目標） | 實測整體 logits 誤差 | 實測／預測 |
|---|---|---|---|
| knee A | 1347.4 | 1188.2 | 0.88 |
| knee B | 1236.2 | 1146.3 | 0.93 |
| aggressive A | 2050.0 | 2071.6 | 1.01 |
| aggressive B | 1749.3 | 1740.8 | 1.00 |

  - 可加假設在校正圖上成立。在校正圖上，B 組的整體 logits 誤差確實比 A 低：knee 低 3.5%，aggressive 低 16%。
  - 所以落差不在模擬器，也不在可加性，而在「校正圖上的 logits 誤差」和「held-out 準確率」之間。

- validation（1000 張，原生 .so，分 12 個 chunk 平行推論）上的整體 logits 誤差（每張圖對 FP32 的平方誤差）：

| | A | B | B − A（逐圖配對） | top-1 A → B |
|---|---|---|---|---|
| knee | 133.9 | 130.0 | −2.9%（z −3.9） | 0.728 → 0.718 |
| aggressive | 225.1 | 206.5 | −8.3%（z −8.6） | 0.717 → 0.723 |

  - B 組的 logits 誤差在 held-out 資料上也顯著較低，幅度和校正圖上差不多（knee −3.5%、aggressive −16%），所以 10 張校正圖的代表性不是問題。
  - 問題在 SQNR 這個指標本身：logits 平方誤差降低 3–8%，並沒有變成 top-1 或 loss 的改善。test 上 B − A 仍是 −0.3／−0.2 pp，都不顯著。
  - 以 A6 換權重位元，確實減少了整體 logits 雜訊，但沒有減少影響分類的那部分誤差。為什麼 activation 雜訊和權重雜訊對分類的影響不同，還沒驗證。

### Qwen3（LM）支援格式擴充到和 ResNet 相同（2026-11-26，使用者要求）

- `lm_tools`：
  - 權重：INT4–8 加 47 個原生 posit；activation：int4／int6／int8、47 個 posit，加上原本的 f16。
  - 預設候選不變。
  - 錯誤訊息以格網描述，例如「p8e3」會被拒，並提示「p8e0-2」。
  - ADAROUND 只收 INT 權重。OS+ 的目標格式維持 INT 權重和 int8／p8e1 activation。
  - USE_SQNR（GPU torch 查表）擋掉超過 16 bits 的 posit。
  - 量化器標籤改為 `unscaled posit<N,ES> of each p<N>e<ES>`。
  - 實驗設定附 `number_formats`：
    - posit 權重：BC／SQNR（≤16 bits）；
    - posit activation：BC／SQNR（≤16 bits）；
    - f16：BC／SQNR；
    - HAWQ 只收 INT 權重。
- 原生 BC（`lm_worker._native_bc`）：
  - 工具把池的權重／activation 格式傳給 worker。
  - 改為按格式快取：第一次算 GRID11 加上所需格式，之後只補算缺少的格式，再合併回快取。
  - `run_native_bc_pipeline.native_tables(formats=…)`；超過 8 bits 的 posit activation 統計會連結 posit runtime。
- 編譯：超過 8 bits 的 posit activation 會連結對應格式的 posit runtime。
- CLI：`lm-run` 新增 `--rule-weight-formats`、`--rule-activation-formats`、`--rule-min-candidates`。
- 測試：298 項。新增 LM 測試：posit 格網池的資源、ADAROUND 拒 posit、SQNR 拒 p32、BC payload 帶格式、`number_formats`。
- tiny Qwen3 實機驗證（`scratchpad/lm_posit_check.py`、`lm_posit_replay.py`）：
  - 原生 BC：新格式（p4e0、p4e2、p6e2 權重；p8e0、int6、p16e1、f16 activation）都是有限值。第二次呼叫只補算 2 個缺少的格式，原本的值逐位元不變；第三次全部命中快取。
  - 混合配置（p4e2／p6e1／p8e0／int4／int6 權重 × p8e0／int6／p16e1／f16／int8／p6e2 activation）：原生編譯通過、沒有 warning。validation NLL 原生 6.23297，PyTorch 重播 6.23308，差 1.1e-4，在已知的實作雜訊範圍內。
  - GPU SQNR 能估 p4e0／p4e2 權重，以及 p8e0／p8e2／p16e1／int6 activation。
  - 規則式 lm-run（W4–8、A6＋A8）在 tiny 上整條流程跑通。

#### Qwen3 A／B：activation 固定 A8 vs A6＋A8（2026-11-26，使用者要求）

- 設定：Qwen3-0.6B，knee 上限；規則式：原生 BC（10 個校正 window）→ MILP 一次 → 編譯 → validation（32 個 window）→ test（64 個 window）。權重候選 W4–W8。
- 結果在 `runs/qwen3_ab_{A,B}_20261126`。

| | A（A8） | B（A6＋A8） |
|---|---|---|
| 分配 | 權重 int4×46、int5×104、int6×41、int7×2、int8×3；activation 全部 A8 | **和 A 完全相同**（沒有任何一層選 A6） |
| validation NLL | 4.207 | 4.207 |
| test NLL（PPL） | 4.435（84.4） | 4.435（84.4） |
| 時間 | 1483 秒（含 BC 首次計算） | 347 秒（BC 命中快取） |

- BC 評估 int6 activation 的代價極高：同樣的權重格式下，A6 比 A8 多出的成本中位數 87.6（最小 5.4，最大 17525）。換來的權重成本差異只有十幾到幾十（例如 L0 q_proj：int4 38.1 對 int8 12.6），所以 MILP 從不選 A6。這和 Qwen3 有大離群值一致：per-tensor INT range 被撐寬，降 2 bits 的代價很大。
- 對照：11/14 的規則式 run（權重 int4／6／8 × activation int8／p8e1／f16，同一個 context 的 test window）test NLL 3.622（PPL 37.4）。只用 A8 時差了 +0.81 nat/token。兩者設定不完全相同（權重格式、候選數），但差距遠大於設定差異能解釋的範圍。
- 結論：在 Qwen3 上，activation 的關鍵是「格式家族」（f16／posit 能承受離群值），不是 INT 的位元數。下一步應該比較開放 f16／posit activation 的組合。

#### Qwen3 C／D：開放 posit／f16 activation（2026-11-26，使用者要求）

- 設定：和 A／B 相同（Qwen3-0.6B knee 上限、規則式原生 BC → MILP → 編譯 → validation 32 個 window → test 64 個 window，權重 W4–W8 INT），只改 activation 候選。
  - C：int8、p8e0、p8e1、p8e2、f16（8-bit posit 的 BOPs 和 int8 相同）。
  - D：C 加上 int4、int6，以及 p4–p7 的所有 es（e0–e3，16 個）；每個 site 115 個候選。
- 不加 bf16：快取裡的 BC 值顯示，bf16 在 196 個 site 都比 f16 差 54–100 倍（同樣 16 bits）。原因是 Qwen3 的最大 activation range 只有 6861（L2 Down 輸出），f16 不會溢位，尾數又多 3 bits。
- int4／int6 已經在快取裡，加進 D 不用多算。同位元時 posit 大多勝過 INT（p6e1 < int6 有 192/196 個 site，p4e1 < int4 有 190/196 個 site）。
- 結果在 `runs/qwen3_cd_{C,D}_20261126`。

| | A（A8） | 11/14 規則式（W int4／6／8 × A int8／p8e1／f16） | C | D |
|---|---|---|---|---|
| activation 選擇 | int8×196 | p8e1×185、f16×7、int8×4 | p8e1×146、p8e2×41、p8e0×5、f16×4 | p8e1×72、p7e1×53、p6e1×22、p8e2×22、f16×21、p6e0×3、p7e2×3 |
| 權重 | int4×46、int5×104、int6×41、int7×2、int8×3 | int4×111、int6×81、int8×4 | int4×60、int5×98、int6×34、int7×1、int8×3 | int4×43、int5×114、int6×34、int7×2、int8×3 |
| BC 目標值 | 10377 | — | 1442 | 1197 |
| validation NLL | 4.207 | — | 3.357 | 3.345 |
| test NLL（PPL） | 4.435（84.4） | 3.622（37.4） | 3.558（35.1） | 3.554（35.0） |
| 時間 | 1483 秒 | — | 310 秒（快取） | 1481 秒（BC 補算 17 個格式） |

- 成對比較（同樣的 64 個 test window，以 window 為單位的比值估計標準誤）：
  - C − A：−0.877（SE 0.029），64/64 個 window 都較好。
  - C − 11/14 規則式：−0.064（SE 0.012）。差在可選 int5／int7 權重，以及 p8e0／p8e2 activation。
  - D − C：test −0.0035（SE 0.0077，95% CI [−0.019, +0.012]），validation −0.0127（SE 0.0112）。**不顯著。**
- 四組都打滿 BOPs 上限（2.2377 T）。C 的權重 bytes 266M 低於 273M 上限，其餘打滿。
- int4／int6 activation 在 D 沒有任何 site 選。
- D 的做法：
  - 在 o_proj／down／gate／up 用 6–7 bit posit activation（81 個 site），把省下的 BOPs 換成 21 個 f16。
  - f16 主要放在 L12–L26 的 k_proj／v_proj，加上 L2／L27 Down 和 L27 gate。
- BC 高估了 D 相對 C 的優勢：
  - 以 A→C 的換算（BC 減少 8935 對應 −0.877 nat，約 9.8e-5 nat/單位）來看，D 比 C 少 245 單位，預測約 −0.024 nat。
  - 實測 test −0.0035，validation −0.013，大約是預測的 1/2 到 1/7。和 OLMoE「BC 高估自身優勢 2–6 倍」一致。
- 結論：
  - Qwen3 的關鍵是 activation 用 posit／f16，同 BOPs 的 8-bit posit 就拿到幾乎全部的收益（−0.88 nat）。
  - 再開放 4–7 bit posit，BC 認為更好，但實測差異落在雜訊內，BC 還要多算約 20 分鐘。
  - int4／int6／bf16 activation 沒有用處。

#### Qwen3 INT activation 候選和權重相同（2026-11-26，使用者要求）

- `lm_tools.INT_ACTIVATION_FORMATS` 從 int4／int6／int8 改為 int4～int8，和權重相同。原生 pass 本來就接受 int4–int8 activation（`parseFormatTag`），BC 快取的 GRID11 也已有 int5／int7 的 C 值。
- 預設候選不變（權重 int4／int6／int8，activation int8／p8e1／f16）。預設只用在 Quantization Policy 登錄池時沒有填格式，以及規則式沒有指定 `--rule-*-formats` 的情況。
- 測試 298 項通過；LM 的 posit 格網池測試加了 int7 activation 的 BOPs 檢查（等於 int8 的 7/8）。
- CNN 工具仍是 int4／int6／int8 activation；MoE 仍是原本的清單。

### Qwen3-0.6B 第一次 live agent 整條流程（2026-11-26，使用者要求）

- 設定：`runs/live_lm_qwen37flash_20261126/attempt.CZ8iyk`。qwen/qwen3.7-flash（Alibaba），prompt 0.32，FOUR_AGENT、COMPACT＋BOUNDED，knee 上限，開放完整格式表。預算：60 步、LLM $0.30、工具 7200 秒、牆鐘 3 小時。GPU worker 開啟。
- 過程（31 步，1704 秒，LLM $0.0177）：
  - 池 1：權重 int4／5／6／8 × activation int8／p8e1／f16（activation 用預設）。
  - Evaluation 選 USE_BC，`calibration_samples` 4，沒命中快取，花 630 秒。
  - SOLVE_MILP → 編譯 → validation 3.355 → ACCEPT。
  - 想試其他量化器時，QP 照 `number_formats` 的簡寫送出 `["p6e0-3","p8e0-2","p10e0-2"]`，被 SCHEMA_INVALID 拒絕。錯誤訊息也用同樣的簡寫，agent 改回預設的權重 int4／6／8。這個池是池 1 的子集，同一張 BC 表算出 validation 3.437（比池 1 差 0.082，SE 0.016），之後 STOP。
  - 其他無效步驟：
    - reason_codes 格式錯 1 次；
    - QP 的 REQUEST_MEASUREMENT 把方法寫成 `USE_BC`，可用的名稱是 `BC`，被拒 2 次；
    - 協調者沒呼叫 submit_action 1 次；
    - 少了 task_request 1 次。
- 結果（同樣的 64 個 test window，成對比較）：

| | test NLL | live − 該組 |
|---|---|---|
| live agent（W int4／5／6／8；A p8e1×186、f16×7、int8×3） | 3.559 | — |
| 規則式 C | 3.558 | +0.0015（SE 0.0065） |
| 規則式 D | 3.554 | +0.0050（SE 0.0089） |
| 11/14 規則式（W int4／6／8 × 同一組 activation） | 3.622 | −0.0625（SE 0.0114） |
| A（A8） | 4.435 | −0.876（SE 0.028） |

- 解讀：
  - agent 的配置和規則式 C 組在雜訊內相同。
  - 和 11/14 相比，agent 用了相同的 activation 候選，只多了 int5 權重，就拿到 C 組相對 11/14 的全部收益（−0.06）。所以 C 組多出的 p8e0／p8e2、int7 幾乎沒有貢獻，收益來自 int5 權重。
  - agent 沒有自己試 posit activation。它唯一一次嘗試因為簡寫格式被拒，之後就退回預設。
- 待修（尚未實作）：
  1. 拒絕訊息和 `number_formats` 要寫出能直接使用的格式名稱，說明 `p6e0-3` 是 p6e0、p6e1、p6e2、p6e3 的簡寫。
  2. 新池如果是既有池的子集（同一個量化器），提醒 agent：用同一張成本表，MILP 的最佳值不會更好。
  3. 委派時可考慮接受 `USE_BC` 當作 `BC` 的別名。

### posit 簡寫展開、被涵蓋的池提醒（2026-11-26，使用者同意；prompt `agentic-mpq-roles/0.33`，測試 300 項）＋ Qwen3 live 再跑 1 次

起因是第一次 Qwen3 live run 的兩個問題：
- QP 照字面送出簡寫 `p6e0-3`，被拒後退回預設格式；
- 第二個池是第一個池的子集，浪費一次完整評估。

- **posit 簡寫**（`formats.py`）：
  - `NAMING_NOTE` 說明 `p6e0-3` 代表 p6e0、p6e1、p6e2、p6e3，參數要寫完整名稱。
  - `format_list_error` 逐項列出問題：重複的格式；簡寫會展開成要寫的名稱，例如「"p6e0-3" is shorthand, not a format name: write ["p6e0", "p6e1", "p6e2", "p6e3"]」；沒有提供的格式也會列出。最後附上可用格式和簡寫說明。
  - LM 的 `listed` 和 CNN 的 `formats_of`／`acts_of` 改用這個訊息。
  - LM 和 CNN 的 `number_formats` 加上 `naming` 欄位。
  - PROPOSE_CANDIDATE 的說明在格網後面註明這是簡寫。
- **被涵蓋的池**（`Runtime._covered_by`）：
  - 條件：新池和另一個池的量化器相同、模型版本相同，兩者都不是搜尋範圍（沒有 `parent_pool_id`），而且每個 site 的候選都包含在那個池裡。
  - 符合時，登錄結果附 `covered_by: {pool_id, note}`。note 說明：同一張成本表、同樣上限下，MILP 不會比對涵蓋池的結果更好；要找新配置，得加那個池沒有的格式或換量化器。
  - `candidate_pools` 的檢視（FULL、COMPACT 目錄、READ_CONTEXT）和 run_facts 的池清單也會附上。
  - 完全相同的池再次登錄時附 `already_registered`。只提醒，不拒絕。
- 測試 300 項（新增 2 項：簡寫展開的拒絕訊息與 `naming`；被涵蓋池的提醒，涵蓋池本身和有新格式的池都不附）。

#### Qwen3 live 第 2 次（prompt 0.33，`attempt.EBzOuJ`）

- 28 步，767 秒，LLM $0.0158。BC 兩次都命中快取（4 個 window 那張來自第 1 次 run，10 個 window 那張來自規則式）。
- 過程：
  - 池 1：W int8 × A int8（agent 稱為「基線」）。BC 和 DIAGNOSE_RISK 都跑了，evaluation 子任務的 LLM 額度在這時用完。
  - MILP 和 PARETO_BEAM 都回 INFEASIBLE：全 int8 本來就超過 knee 上限。LM 沒有 CNN 的可行性預檢。
  - 池 2：W int4–8 × A int4–8，**只有 INT activation**。MILP 的最佳值 10376.6，和規則式 A 組相同，分配也一樣（activation 全部 int8）。
  - validation 4.207 → ACCEPT → STOP。只用了 1 次完整評估、351 秒工具時間；預算是 6 次、7200 秒。
- test NLL 4.435（PPL 84.4），**和規則式 A 組逐位相同**，比第 1 次 live run（3.559）差 0.876。
- 0.33 的兩項修正這次都沒派上用場：agent 沒有試 posit；池 1 被池 2 涵蓋，但那是事後的事。
- 其他無效步驟：委派格式錯 1 次；`calibration_samples` 不在 [2, 4, 10] 之內 1 次；ACCEPT 把 candidate id 放進 targets 1 次。
- 解讀：
  - 兩次 live 的差別幾乎全在 activation 有沒有放 p8e1／f16。第 1 次是因為照用預設才放到；第 2 次 agent 自己寫了全 INT 的清單。
  - agent 不知道 Qwen3 的 INT activation 代價很高。
  - LM 沒有 CNN 的決策輔助：可行性預檢、run_facts、stop_review、search_review、auto_preview_pools。所以不可行的池沒被擋下，只做 1 次評估就停止時也沒人提醒。

### LM 的決策輔助移植（2026-11-26，使用者同意；prompt `agentic-mpq-roles/0.34`，測試 303 項）＋ Qwen3 live 連跑 3 次

起因是第 2 次 Qwen3 live run：W8A8 池沒有被擋下，之後只做 1 次評估就 STOP。原因是 CNN 的決策輔助都沒有接到 LM。

- **可行性預檢**（`lm_tools.reachable_check`，PROPOSE_CANDIDATE 和 QUANTIZE_CANDIDATE 的 precheck）：
  - 每個 projection 都取最小候選時，如果 size 或 BOPs 仍超過上限，就以 `NO_FEASIBLE_ALLOCATION` 退回，不扣額度。
  - 訊息列出各上限的最低占比，以及加哪個較小的權重或 activation 位寬就能達到上限。格式寫完整名稱；ADAROUND 只列 INT。
  - 在 Qwen3 knee 上，W8A8 的 size／BOPs 都需要上限的 161%，加 4-bit 權重可降到 81%。
- **`run_facts`**（`lm_run_facts_spec`）：
  - 路徑：新池（PROPOSE_CANDIDATE＋USE_BC＋MILP＋編譯＋FULL_EVAL，14 步）、ADAROUND 池（GPU）、既有池再搜尋（8 步）。
  - 設定：weight_rounding（NEAREST／ADAROUND）、model_transform（NONE／OS_PLUS_SCALE_ONLY）、權重格式、activation 格式。
- **開啟的開關**：`stop_review`、`search_review`、`accept_min_paired_sigmas` 1.0、`noise_paired_sigmas` 2.0。
- **逐 window 成對比較**（`paired_window_differences`）：
  - FULL_EVAL 結果附上和其他已量測候選在同一組 validation window 上的 NLL 差與標準誤（比值估計）。
  - 接受門檻、vs_incumbent 和 search_review 都用這個值。
- **STOP_REVIEW／SEARCH_REVIEW 附上 `formats_not_tried`**：還沒有池提供過的權重／activation 格式，全部寫完整名稱。這是 Runtime 共用的，CNN 也一樣。
- **posit 簡寫**：
  - `NAMING_NOTE` 補充逗號形式（`p8e0,2` 代表 p8e0、p8e2）。
  - `expand_shorthand` 能展開 `p6e0-3`、`p8e0,2`、`p4e0-1,3` 這類寫法。
  - CNN 可行性預檢的提示也改寫完整名稱。
- `objective.noise` 的說明改成「在同一組 validation images 或 windows 上逐樣本比較」。
- 測試 303 項（新增 LM：W8A8 預檢、STOP_REVIEW 列出沒試過的格式、逐 window 成對差；簡寫測試加上逗號形式）。沒有 auto preview（LM 沒有 PREVIEW_POOL）。

**3 次 live 結果**（`runs/live_lm_qwen37flash_20261126`，knee，qwen3.7-flash，FOUR_AGENT、COMPACT＋BOUNDED，同一版程式）。第 2 次的第一個 attempt（`attempt.la4xKq`）在 AdaRound 跑到一半時，被 Claude Code session 重啟連帶殺掉，不算結果（目錄內有 `ABORTED.txt`），以 `attempt.9TOshG` 重跑。

| run | 步數／時間／費用 | 池（權重 × activation） | validation | test NLL | vs 規則式 11/14（3.6218） | vs 規則式 C（3.5578） |
|---|---|---|---|---|---|---|
| r1 `XpiGLB` | 53 步／98 分／$0.034 | int4／6／8 × int8／p8e1／f16 | 3.4009 | 3.6221 | +0.0003 ± 0.0051 | +0.064 ± 0.013 |
| r2 `9TOshG` | 60 步（上限）／101 分／$0.042 | 同上；另一個 AdaRound 池 | 3.4292 | 3.6463 | +0.025 ± 0.006 | +0.089 ± 0.012 |
| r3 `COEjGk` | 16 步／9 分／$0.009 | int4–int8 × int8／p8e1／f16 | 3.3550 | 3.5676 | −0.054 ± 0.012 | +0.010 ± 0.007 |

（逐 window 成對差，比值估計，64 個 test window。）對照：live 第 1 次（0.32）3.559、第 2 次（0.33）4.435、規則式 D 3.554。

- **結果仍取決於池裡有沒有 int5 權重**。r3 一開始就選 int4–int8，等同規則式 C（在雜訊內）；r1、r2 都停在預設的 int4／6／8，跟 11/14 規則式同一組格式。
- **決策輔助有運作**：
  - W8A8 這類不可行的池沒有再出現。
  - STOP_REVIEW 一共擋下 r1 2 次、r2 2 次、r3 1 次提早停止，SEARCH_REVIEW 觸發 r1、r2 各 1 次。
  - 但兩者都列出「沒試過的權重 int5、int7」，agent 都沒有照著去試：被擋下後只在同一池再搜尋，或直接再送 STOP（r3）。
- **r2 比 11/14 規則式差 0.025（4.3 SE）**：池的格式相同，但 agent 第一次 MILP 的配置 validation 3.429，比規則式的 3.412 差。之後同池再搜 3 次（3.424、3.428、3.432），都沒超過接受門檻。
- **AdaRound**：
  - r1 選了 int4／5／6 三種格式，跑到第 23 層時碰到 3600 秒上限逾時（`TOOL_TIMEOUT`），白花 1 小時。
  - r2 選 int4／6（int8 不做 AdaRound），2,959 秒跑完，重建誤差中位數 0.45 倍；但 QP 同時把 activation 縮成 int8／p8e1、拿掉 f16，validation 3.686，比預設池差。
  - 問題在時間估計：Qwen3 每種 ≤6-bit 格式約 1,420 秒（196 個 projection），工具說明卻寫「15–30 分鐘」、SECONDS_HINT 900、上限固定 3600 秒，只在 1 種格式時成立。
- **OS+**：3 次都沒被呼叫。5 次 TUNE_QUANTIZER 委派只有 r1 第 23 步設 `ALLOW_MODEL_TRANSFORM`（那次 QP 選了 AdaRound），其餘都是範例的 `PINNED`。另外檢查到 Runtime 問題：PINNED 任務裡 OS_PLUS 仍會出現在可選動作，呼叫後整個 OS+（匯出圖、搜尋、套用）都跑完、扣了額度，才在提交模型時以 `VERSION_PINNED` 拒絕。所有 run 的紀錄裡這種拒絕還沒發生過。

### LM AdaRound 的預留時間與逾時、OS+ 的 PINNED 修正（2026-11-27，使用者同意；prompt `agentic-mpq-roles/0.35`，測試 305 項）

- `QUANTIZE_CANDIDATE`（LM）改成跟 CNN 一樣依格式預留：每種 ≤6-bit INT 權重格式 `ADAROUND_SECONDS_PER_FORMAT` 1,500 秒（`seconds_fn`；預設 int4／6／8 → 3,000 秒；int4／5／6 → 4,500 秒）。只要剩 1,500 秒就提供，實際格式的秒數不夠時在執行、扣款前以 `BUDGET_EXCEEDED` 拒絕。`SECONDS_HINT` 由 900 改為 4,500（3 種格式的上限）。
- worker 的逾時改為預留秒數的 1.5 倍（2 種 4,500 秒、3 種 6,750 秒），不再固定 3,600 秒；OS+ 的兩個 GPU 呼叫改用自己的 `os_plus` 上限（仍是 3,600 秒）。
- 工具說明從「About 15-30 min」改為「每種格式約 25 分鐘，int4＋int6 約 50 分鐘，呼叫會預留這麼多 tool_seconds」；run_facts 的 ADAROUND 路徑附上每種格式的秒數。
- 影響：run_facts 的路徑用上限計算，ADAROUND 路徑需要 4,500＋2,400（USE_BC）＋120＋900＋900 = 8,820 tool_seconds。用 live run 的 7,200 秒預算時，這條路徑從一開始就標為付不起（工具本身仍可呼叫，2 種格式 3,000 秒）；LM 預設預算 10,800 秒則付得起。
- 新測試 `test_adaround_holds_and_waits_by_its_formats`：預留秒數依格式數、3 種格式在只剩 2 種的秒數時被拒且 worker 沒被呼叫、額度沒扣，以及逾時是預留的 1.5 倍。

**OS+ 與 PINNED（Runtime 共用，CNN／LM 都適用）**
- 原本：PINNED 任務裡 OS_PLUS 仍在 allowed_actions；呼叫後匯出圖、OS+ 搜尋、套用都跑完並扣額度，才在提交模型時以 `VERSION_PINNED` 拒絕（用測試環境重現：worker 跑了 `export_graph`、`os_plus_search`、`apply_os_plus`，tool_calls 2 → 1）。所有 run 的紀錄裡還沒發生過。
- 修正：
  1. 堆疊上有 PINNED 子任務時，`commit="model"` 的工具（OS_PLUS）不出現在 allowed_actions。
  2. 硬送時，在一般的 `UNSUPPORTED_ACTION` 之前、以及 `_run_tool` 的 precheck／扣款之前，就以 `VERSION_PINNED` 拒絕；訊息說明「只在以 version_policy ALLOW_MODEL_TRANSFORM 委派的 TUNE_QUANTIZER 任務中執行；沒有執行、沒有扣款」。提交時的檢查保留作防線。
  3. 委派說明：run_facts 的 `settings.model_transform` 有沒試過的轉換時，加 `requires`：「model_transform OS_PLUS_SCALE_ONLY needs a TUNE_QUANTIZER delegation with version_policy ALLOW_MODEL_TRANSFORM: under PINNED (the delegation examples' value) OS_PLUS is not offered」；STOP_REVIEW、SEARCH_REVIEW 的訊息在「沒用過的設定」之後附上同一句。委派範例仍是 PINNED（沒有改成預設允許轉換）。
- 測試：`test_os_plus_needs_an_allow_model_transform_task`（LM：run_facts 與 STOP_REVIEW 的說明、PINNED 時不提供、硬送被拒且 worker 沒被呼叫、額度沒扣）；`test_pinned_tasks_cannot_transform_and_transforms_deliver_the_new_version` 補上同樣的檢查，以及 ALLOW_MODEL_TRANSFORM 時有提供 OS_PLUS。

### 每次 run 的經驗只留在該 run：工具說明與 BC 扣款（2026-11-27，使用者決定；prompt `agentic-mpq-roles/0.35` 凍結為評估版本，測試 306 項）

研究框架定為 H3（`research_plan.md`：Agent 依回饋選 OS+／Quantizer Config／Precision，優於固定策略）：agent 的經驗只來自同一次 run 的回饋，不做跨 run 的經驗累積。據此：

- **工具說明拿掉在評估模型上實測的結論**，只留定義、機制與成本：
  - LM OS_PLUS：拿掉「Qwen3-0.6B 上 112 組有 111 組改變；BC knee 配置變差 +0.0185 ± 0.004」。
  - LM USE_HAWQ：拿掉「40–45／196 個 trace 為負、兩個 seed Spearman 0.94、int4 成本與 BC 幾乎不相關（0.04）」；保留機制「H 不定時 Tr 為負，負成本使該 projection 傾向被量化」。
  - CNN USE_HAWQ：拿掉 ResNet18 上的 seed 穩定度、與基準 HAWQ 的一致性、10 樣本／50 probes 雜訊大、200 probes 無益；只留時間（約 5–25 秒）。
  - 保留 LM QUANTIZE_CANDIDATE 的機制說明（BC 權重項逐 channel、不含 AdaRound 利用的輸入相關，可能低估 AdaRound；SQNR 端到端）。
- **BC 的跨 run 管道**：context 的 native 統計快取（依 window 數與格式）由所有 run 共用，原本讓前面 run 算過的東西改變後面 run 的時間與扣款（r2 選 2 個 window 時重算 516 秒；之後的 run 只要 2 秒），結果裡也有 `native_statistics_cached`。
  - Runtime 新增 `Tool.nominal_seconds(proposal, state)`：有定義時，呼叫預留並扣這個固定秒數，不扣實測時間（`tool_seconds_total` 仍記實測）。guide 顯示「Holds and is charged …: a fixed time by its arguments and this run's earlier calls」。
  - LM `USE_BC`：2／4／10 個 window 扣 540／660／1080 秒（`BC_FRESH_SECONDS`，照沒有快取時的實測）；這次 run 已用同樣 window 與模型版本估過池內全部格式（例如 AdaRound 池）扣 30 秒（`BC_REUSE_SECONDS`）。SECONDS_HINT 由 2400 改為 1080。
  - agent 看得到的 USE_BC 結果拿掉 `native_statistics_cached`、`timing`、`wall_seconds`（仍留在 tool_runs 的 response.json）；QUANTIZE_CANDIDATE 與 run_facts 路徑說明裡提到快取的字句改成「這次 run 已估過的格式」。
  - 剩下的間接管道：walltime 預算仍是實際時間，快取命中會讓剩餘 walltime 多一些；import 後的模型快取每個 run 都已存在，對各 run 相同。CNN 的工具快取本來就是每個 run 各自一份。
- 順手修正：LM `OS_PLUS` 原本沒有 SECONDS_HINT（預留 60 秒，實際 3–6 分鐘），改為 360 秒。
- run_facts 路徑需求（上限）：新池 3,005、AdaRound 池 7,500、既有池再搜尋 1,920 tool_seconds；live 預算 7,200 秒時 AdaRound 路徑一開始付不起，LM 預設 10,800 秒付得起。
- 新測試 `test_bc_is_charged_a_fixed_time_whatever_the_shared_cache_holds`：fake worker 立即回覆仍扣 1080；結果不含快取欄位；同格式 AdaRound 池扣 30；換 2 個 window 扣 540。
- **凍結**：0.35 為評估版本。之後 prompt 或工具說明的任何改動都要升版並記錄；報告結果時用開發過程沒用過的模型或資源設定（例如 Qwen3 aggressive 點）。比較對象是事前定的規則式（11/14 預設格式）；C 組（事後挑的格式）只當參考上限。

### LM 完整量化器方法（一）：STOCHASTIC rounding（2026-11-27，使用者要求；prompt 升為 `agentic-mpq-roles/0.36`，開發中，四項做完才凍結；測試 308 項）

使用者要求 LM 也接上和 CNN 相同的量化器方法，依序做：(1) STOCHASTIC rounding、(2) range 方法（MINMAX／PERCENTILE／MSE／KL＋對稱性）、(3) PER_TENSOR 權重、(4) PREVIEW_POOL。這一節是 (1)。

- `lm_worker.stochastic_round`（CPU）：在四捨五入量化器的 per-output-channel 格點上（scale = max|w|/qmax），每個權重以小數部分為機率往上取整（不偏）；每個 channel 的 max|w| 保持不變，pass 重新量化時不會改動。每個（site, 格式）用自己的亂數產生器（seed, site 序號, bits），所以同一個 seed 下某格式的 rounding 不受池內其他格式影響。輸出和 AdaRound 相同的 codes／scale 檔，BC、SQNR、HAWQ、編譯沿用同一套 pre-rounded 權重路徑。
- `QUANTIZE_CANDIDATE`：`rounding` 可為 STOCHASTIC 或 ADAROUND（預設 ADAROUND，和原本相同），STOCHASTIC 帶 `seed`（預設 0），不接受 `calibration_samples`、不接受 posit 權重。沒有 GPU worker 時工具仍提供（只有 STOCHASTIC），ADAROUND 以 `CAPABILITY_MISSING` 拒絕。STOCHASTIC 預留 180 秒，逾時 1,800 秒。說明只寫機制：不偏、期望平方誤差比四捨五入大。
- `run_facts`：weight_rounding 的值加入 STOCHASTIC（需要 QUANTIZE_CANDIDATE）；QUANTIZE_CANDIDATE 路徑附註兩種 rounding 的預留秒數。
- **Qwen3-0.6B 實模型檢查**（int4／int6／int8，seed 0）：
  - rounding 85 秒（CPU）；pass 重新量化 0 step 變化；編譯 verified（196 個 site 用 pre-rounded 權重）。
  - BC：C 完全相同；B（stochastic／nearest）中位數 int4 2.005、int6 2.000、int8 1.999（範圍 1.94–2.42），符合小數部分均勻時的理論值 2；同格式再估一次 BC 28 秒（扣 30 秒）。
  - 全部 int6＋int8 activation 的 smoke window（1 個）：nearest 3.809、stochastic 3.954。只是方向檢查，不是品質結論。
- 新測試：worker 的數值測試（每個 channel 的 max 不變、pass 量化後不變、只取 floor／ceil、不偏、誤差大於四捨五入、同 seed 可重現）；工具測試（參數拒絕、seed 進入 quantizer、BC／編譯用 rounded 權重、沒有 GPU 時的行為）。

**逐層選擇的問題（2026-11-27，待使用者決定）**：使用者問 rounding 與 range 能否由 agent 逐層選。資料路徑支援（編譯時每個節點有自己的 scale／zp，rounded 權重依（site, 格式）存）。限制：
- 原生 BC 的誤差量測每個 activation tensor 只用一組 range（同一 tensor 的多個消費者共用，所有 INT 位寬共用），所以 range 只能逐 tensor 選（q/k/v 共用輸入，gate/up 共用輸入）；而且 range 編進誤差量測的 build，每種 range 都要重跑原生 BC（10 個 window 實測 1,117 秒，其中誤差 749 秒）。
- BC／HAWQ 的權重項是逐元素誤差平方，四捨五入永遠最小，無法逐層比較 rounding；只有 SQNR 能。
- 建議：agent 用「池預設值＋少數分組覆寫」（依角色群組與層範圍），估計器逐 tensor 自動挑 range 之後再視預算加入；任何逐層機制也要開放給規則式網格與非 LLM 搜尋。

### LM 完整量化器方法（二）：activation range 方法、真正的對稱量化、分組覆寫（2026-11-28，使用者決定；prompt `agentic-mpq-roles/0.36` 開發中；測試 313 項）

使用者決定：逐層選擇用「池預設值＋分組覆寫」；SYMMETRIC 做真正的對稱（zero-point 0、scale = T／(2^(b−1)−1)，和 CNN 定義相同），為此修改 C++ pass。

- **C++ pass**（`ONNXToMixedPrecision.cpp`）：BC 誤差統計新增 `MIXEDP_STATS_SYMMETRIC=1`，INT 格式改用 `intSymmetricParams`（T = max(|lo|, |hi|)，scale T／(2^(b−1)−1)，zero-point 0，整數範圍 [qmin, qmax]）。編譯路徑本來就由 Python 逐節點給 scale／zero-point，不需要改。已重新編譯 onnx-mlir 與 onnx-mlir-opt。
- **mixed_precision**：`eval_random_mixed_precision.int_qparams_symmetric`；`node_formats_env(..., symmetric=False)`。
- **lm_worker**：
  - `calibrate_ranges`（PyTorch，有 GPU 時用 GPU）：每個 projection 輸入／輸出 tensor 依計畫（{tensor: [方法, 百分位]}）在前 n 個 calibration window 上兩次掃描（min／max，再做數值與絕對值直方圖 2,048 bins），用 `lm_range` 算 range。MINMAX／PERCENTILE／MSE／KL，affine 或對稱；MSE／KL 依 `range_bits` 位寬最佳化；沒有列在計畫裡的 tensor 保留目前的 range（模型版本或 context 的）。
  - BC、編譯、SQNR 改讀池自己的 range 檔（payload `ranges`＋sha256，經 `_verify_file` 檢查）與 `activation_symmetric`。原生 BC 的快取鍵加入 symmetric，誤差統計的 build 會繼承 `MIXEDP_STATS_SYMMETRIC`。SQNR 的 `DeviceQuant.act` 支援對稱。
  - `stochastic_round` 支援 `sites` 子集。
- **lm_tools**：
  - PROPOSE_CANDIDATE 與 QUANTIZE_CANDIDATE 都接受 `activation`：`symmetry`、`range_method`（BASELINE_FIXED／MINMAX／PERCENTILE／MSE／KL）、`percentile`、`range_bits`（4–8，預設 8）、`calibration_samples`、`overrides`（最多 4 組 {tensor: input|output, roles, layers, range_method, percentile}，依序套用）。同一 tensor 被多個 projection 讀（q/k/v、gate/up）時是同一個 tensor，指定其中一個角色就會一起改。參數錯誤在執行前以 `SCHEMA_INVALID` 拒絕、不扣額度。
  - QUANTIZE_CANDIDATE 的 `rounding_scope`（{roles, layers}）：只有這些 projection 用 STOCHASTIC／ADAROUND，其他保持四捨五入；ADAROUND 的預留時間依權重比例縮放（至少 120 秒）。
  - 池的記錄：`activation.range_scope`、`overrides`、`range_bits`、`calibration_samples`、自己的 `ranges`；`weight.rounding_scope`、`rounding_sites`。
  - USE_BC 扣款：同模型版本、同 range 檔、同對稱、同 window 數，且這次 run 已估過池內所有格式時才扣 30 秒；否則照新的原生統計扣。
  - run_facts 設定新增 `weight_rounding_scope`、`activation_symmetry`、`activation_range_method`、`activation_range_scope`。
  - 預留秒數：校準 range 60 秒（`RANGE_SECONDS`）。BC 結果的 `ranges_vs_context_max_rel` 改名為 `prefix_minmax_vs_pool_ranges_max_rel`（clip 型方法本來就會很大，舊名會誤導），並拿掉重複的 `prefix_ranges_vs_fixed_max_rel`。
  - Quantization Policy 的角色說明：「量化器套用到池的每個 site，除非工具參數把設定限制在某些 site 群組」。
- **檢查**：
  - Tiny Qwen3：比對 BC 誤差統計 layout 裡 C++ 實際用的 int_params 與 Python 公式，affine 與對稱各 110 個（tensor, INT 位寬），scale 相對差 0、zero-point 全部一致（對稱時全為 0）。
  - Qwen3-0.6B，10 個 window，308 個 tensor：每種方法 5–12 秒（GPU）。MINMAX 與 context 原本的原生 range 相差最多 6.9e-6（相對 range 寬度）。range 寬度相對 MINMAX 的中位數：PERCENTILE 99.99 0.60、MSE 對稱 8 bit 0.77、KL affine 8 bit 0.76、MSE 對稱 4 bit 0.29（平均 clip 0.5%）。
  - 原生 BC（2 個 window）用 MSE 對稱 8 bit 的 range：534 秒（扣 540）；layer 0 q_proj 的 C 相對 affine 基準：int4 1327→1125、int6 82.4→60.5、int8 5.04→3.79，p8e1 1.087 不變（posit 不用 range）。
  - 編譯（全 int6 權重、int8 activation）verified。同一配置重編兩次 smoke NLL 完全相同（3.80865）；把 context 的 range 明確傳入也相同。MINMAX range（scale 差 ≤ 9.5e-6、zero-point 全同）的 smoke 是 3.837：單一 window 對極小的 range 差異就有 0.03 nat 的變動，所以 smoke 不能當品質指標，品質要看多 window 的配對比較。
- **尚未做**：規則式（`RulePolicy`／CLI）和非 LLM 搜尋還不能用這些設定；評估規格的 LM 網格要在四項做完後一起重新定。

### LM 完整量化器方法（三）：PER_TENSOR 權重（2026-11-28；prompt `agentic-mpq-roles/0.36` 開發中；測試 315 項）

- **做法**：pass 的 INT 權重預設就是 per-tensor（`MIXEDP_WEIGHT_PER_CHANNEL=1` 才是 per-channel）。
  - BC 的權重項 B = Σ_c G_c‖ΔW_c‖²：沿用快取的原生曲率 G，ΔW 改用 per-tensor 量化（numpy，`eval_random_mixed_precision.np_fake_quant_weight`），不需要新的原生統計。同格式、同 range 的池再估 BC 扣 30 秒。
  - 編譯時 per-tensor 池設 `MIXEDP_WEIGHT_PER_CHANNEL=0`；SQNR、HAWQ 的 torch 權重量化（`DeviceQuant.weight(..., per_tensor)`）；STOCHASTIC 與 AdaRound 在 per-tensor 時用整個 tensor 一個 scale 的格點（每列存同一個 scale，沿用 codes／scale 檔）；編譯時 pre-rounded 權重的重新量化檢查也依粒度。
- **lm_tools**：PROPOSE_CANDIDATE、QUANTIZE_CANDIDATE 的 `weight_granularity`（PER_CHANNEL 預設／PER_TENSOR；posit 權重不受影響）；池記錄 `weight.granularity`／`scheme`；`weight_per_tensor` 傳給 BC、SQNR、HAWQ、編譯、STOCHASTIC、AdaRound；run_facts 設定新增 `weight_granularity`；BC 定義註明 ΔW 依池的權重量化器（粒度與 rounding）。
- **檢查**：
  - 單元測試：per-tensor 的 numpy 與 torch 權重量化和 pass 公式逐位元相同；per-tensor stochastic 每列 scale 相同、pass 重新量化不變。
  - Qwen3-0.6B：pass 的 weights 統計模式（`MIXEDP_WEIGHT_PER_CHANNEL=0`）算出的逐 channel 誤差平方和，與 numpy 完全相同（196 個 site × int4／int8，相對差 0）。
  - BC（10 個 window，快取統計）：per-tensor 的 B 相對 per-channel，中位數 int4 10.7 倍、int6／int8 12.3 倍（範圍 2.5–97 倍）；C 完全相同；numpy 重算 40 秒。
  - per-tensor STOCHASTIC（int6）：35 秒，pass 重新量化 0 step，誤差為四捨五入的 2.0 倍；編譯 verified。
  - 編譯 per-tensor int8 權重 verified（`weight_per_channel` false）。

### LM 完整量化器方法（四）：LM PREVIEW_POOL、規則式 CLI；prompt `agentic-mpq-roles/0.36` 凍結（2026-11-28；測試 318 項）

- **LM `PREVIEW_POOL`**（需要 GPU worker）：池的 SQNR 成本表加一次 MILP，`preview.objective` 為最佳配置的預測損害除以 calibration window 數（logit 平方誤差和／window），不同量化器（rounding、粒度、activation range）的池用同一單位比較。這次 run 已有同 window 數、涵蓋池內所有候選的 SQNR 表就沿用。預設 2 個 window；預留每個 window 60 秒。和 CNN 一樣登錄到 `state.previews`，run_facts 新池路徑列為 optional tool；number_formats 的 scoring 加上 PREVIEW_POOL。LM 沒有開 auto preview。
- **規則式**：`RulePolicy` 新增 `weight_granularity`（預覽清單的每一項也可指定）。LM CLI 新增 `--rule-rounding`、`--rule-activation`、`--rule-weight-granularity`、`--rule-preview-quantizers`；CNN CLI 新增 `--rule-weight-granularity`。
- **RulePolicy 修正**：
  - SINGLE_AGENT 加預覽清單時，預覽選完池後 `_quantize` 回傳 None，協調者直接回 None 而停住（CNN 也一樣，只是測試都用 FOUR_AGENT）。改為接著用選中的池往下做；沒有池時 STOP。新增 CNN 迴歸測試。
  - 規則的成本表只算它宣告的估計器：預覽產生的 SQNR 表不再被當成規則自己的表（例如 `estimators=("BC",)` 時只用 BC 做 MILP）。
- **Qwen3 檢查**（aggressive 點，2 個 window，預設格式 int4／6／8 × int8／p8e1／f16，經 Runtime 與真實 worker）：

| 池 | 預覽時間 | preview.objective | 選擇 |
|---|---|---|---|
| 預設（AFFINE、BASELINE_FIXED、PER_CHANNEL） | 82.7 秒（SQNR 75 秒） | 4.450e7 | int4 24、int4+p8e1 123、int6 3、int6+f16 1、int6+p8e1 45 |
| MSE 對稱 range（校準 7 秒） | 79.7 秒 | 4.427e7（−0.5%） | int8 activation 的 site 由 27 增為 35 |
| PER_TENSOR 權重 | 79.8 秒 | 5.279e8（11.9 倍） | int6 增為 42 |

- **凍結**：`agentic-mpq-roles/0.36` 為評估版本。LM 的新量化器方法只經過工具層級的檢查（數值一致性、Qwen3 上能跑通），沒有 live agent run。research_plan H3 前提與 evaluation_spec 已改為 0.36。之後任何 prompt 或工具說明的改動都要再升版。
- **待決定**：evaluation_spec §2.2 LM 網格與 §2.3 預覽順序要依新選項重新定（§7 的 2c）。

### H3 評估：判定標準確認、分析與執行腳本、開始執行（2026-11-28，使用者確認；測試 330 項）

- **§5.4 判定標準（使用者確認）**：單一設定通過 = 3 次 Agent 的 G 中位數 ≥ 50%，且沒有任何一次顯著比預設規則差（test 配對差 95% CI 全在變差那側）。兩個設定都通過才說支持 H3，只過一個寫「部分支持」。預設與人工調整規則的差距量不出來（CI 含 0）時不算 G，只看「不劣於規則式」，在結論中另外列出。
- **`agentic_mpq/h3_eval.py`**（`python -m agentic_mpq.h3_eval plan|run|analyze`）：
  - `plan`：§3 的預算檔（Agent／搜尋用；網格用兩倍時間、不用 LLM）、backend 設定、`plan.json`（每個 run 的完整指令）。
  - `run`：依序執行（以 `setsid nohup` 啟動），每個 run 結束後做一次 test 評估。中斷的 run 移到 `*.aborted-<時間>` 並寫 `ABORTED.txt` 後重跑；沒有 incumbent、執行失敗或 test 失敗寫 `NO_TEST.json`，不重跑。Agent run 先跑 probe，金鑰只從環境變數 `OPENROUTER_API_KEY` 讀。狀態寫在 `status.jsonl`。
  - `analyze`：網格中 validation 最好的格為人工調整規則；逐樣本配對差（LM 用比值估計、CNN 用逐張平均差，CI 用 1.96 SE）、G、§5.4 判定、非 LLM 搜尋的 G、成本與網格的調整成本；輸出 `analysis.json` 與 `analysis.md`。沒有 incumbent 的 Agent run 算失敗。
  - 測試 `tests/test_h3_eval.py`（12 項）：矩陣與指令、啟動器的中斷與失敗處理、G 與判定（通過、顯著變差、沒有配置、差距量不出來）、LM 配對差與 `paired_window_differences` 一致、CNN 指標。
- **執行**：`runs/h3_eval_20261128`。2026-11-28 14:07 啟動 ResNet18 aggressive 的網格 8 個 run 與非 LLM 搜尋。Agent run 等 OpenRouter 金鑰。

#### ResNet18 aggressive 結果（2026-11-28 14:07–18:02；§5.4：通過）

| 比較對象 | test top-1 | 相對預設規則（95% CI） | G（錯誤率／loss） | 工具時間 | LLM 費用 |
|---|---|---|---|---|---|
| 預設規則（int4／6／8、A8、NEAREST） | 65.16% | — | 0／0 | 340 s | — |
| 人工調整（寬格式＋A6＋ADAROUND，validation 最好的格） | 68.43% | +3.27 pp［+2.02, +4.51］ | 100%／100% | 網格 8 run 合計 4,146 s、16 次 full eval | — |
| 非 LLM 自適應搜尋（5 種量化器預覽，選中 ADAROUND） | 68.43% | +3.27 pp［+2.02, +4.51］ | 100%／100% | 1,086 s | — |
| Agent 1 | 68.12% | +2.95 pp［+1.67, +4.24］ | 90%／94% | 920 s | $0.031 |
| Agent 2 | 67.92% | +2.76 pp［+1.52, +4.00］ | 85%／67% | 499 s | $0.015 |
| Agent 3 | 68.66% | +3.50 pp［+2.21, +4.79］ | 107%／96% | 1,190 s | $0.033 |

- 判定：G 中位數 90%，沒有任何一次比預設規則顯著差 → 通過。非 LLM 搜尋的 G 是 100%，高於 Agent 的中位數，所以在這個設定上看不出 LLM 推理的額外貢獻。
- Agent 的做法：Agent 1、3 試過 STOCHASTIC（預覽值最差，仍各花了驗證）後選 ADAROUND；Agent 2 沒試 ADAROUND，停在寬格式＋A4／A6／A8 的 NEAREST，並驗證了一個預覽值 8,131（其他池約 350）的池（validation 15.8%）。失敗分析類別：預覽值已經提示仍驗證。
- 分析腳本修正：整體結論要兩個設定都有結果，只跑完一個時為 INCOMPLETE（原本會顯示 SUPPORTED）。
- Qwen3 aggressive 尚未開始。

#### ResNet18 aggressive：posit 有沒有優勢（2026-11-29 小實驗，規則式、NEAREST，`runs/h3_eval_20261128/posit_check`）

起因：3 次 Agent 的輸出完全沒提到 posit（observation 中出現 204–358 次），等於沒有評估過。

| run | 提供的格式 | 選到的 posit | test top-1 | test loss | 相對 INT 寬格式＋A6（95% CI） |
|---|---|---|---|---|---|
| INT 寬格式＋A6（網格） | 權重 int4–int8；act int6／int8 | — | 67.92% | 1.365 | — |
| (a) ＋posit 權重（BC＋SQNR） | 權重再加 p4–p8 全部 ES（19 種） | 0 層（兩張表的 MILP 都只選 INT，配置與網格那格相同） | 67.92% | 1.365 | 0 |
| (b) ＋posit activation（只用 BC） | act 再加 p6e0–3、p8e0–2 | 18／21 層 activation 用 posit（p6e1 8、p8e0 6、p6e0 3、p8e1 1），權重全 INT | 68.39% | 1.344 | top-1 +0.47 pp［−0.40, +1.33］；loss −0.021［−0.035, −0.007］ |

- posit 權重：在這個點沒有優勢，估計器一層都不選（與 10/09 的五模型結果一致：BN 折疊後的權重沒有 scale，比不過 per-channel INT）。
- posit activation：loss 顯著改善，top-1 不顯著。和人工調整規則（ADAROUND）比，top-1 相同（+0.04 pp［−1.05, +0.97］），loss 較差（+0.034［+0.015, +0.052］）。若以 (b) 計，G 約為 99%（top-1）／80%（loss）。
- 結論：「posit 在 ResNet18 沒有優勢」只對權重成立；activation 有小幅但真實的 loss 改善。Agent 沒有試，是盲點而不是判斷。ADAROUND 與 posit activation 可以並用（AdaRound 只限制權重），這個組合還沒測。

| (c) ADAROUND（INT 權重 int4–int8）＋posit activation（只用 BC） | 選到的格式與 (b) 相同：18／21 層 activation 用 posit，權重全 INT | 68.82% | 1.314 | 相對人工調整規則（ADAROUND＋A6）：top-1 +0.39 pp［−0.52, +1.30］、loss +0.003［−0.011, +0.017］，都不顯著；相對 (b)：loss −0.030［−0.046, −0.015］ |

- 結論（2026-11-29）：在 ResNet18 aggressive，ADAROUND 加 posit activation 與人工調整規則相當（G：top-1 112%、loss 98%，與 100% 的差異都不顯著）。posit activation 的 loss 改善（只在 NEAREST 時顯著）和 ADAROUND 的改善重疊，沒有相加。Agent 沒試 posit，在這個設定上幾乎沒有損失；盲點在 posit 有效的模型（EfficientNet、LM activation）上才可能有代價。

### posit 盲點修正：prompt `agentic-mpq-roles/0.37`（2026-11-29，使用者同意；測試 333 項）

起因：ResNet18 aggressive 的 3 次 0.36 Agent 都沒有評估過 posit（輸出中提到 0 次）。observation 只把 posit 列成格式名稱，沒有任何證據或機制說明會讓 agent 去考慮它。

- **機制說明（只寫定義，不寫實測結論）**：`formats.POSIT_MECHANISM` 放進兩個家族 `number_formats` 的 `posit_vs_int` 欄位。內容：INT activation 每個 tensor 共用一個 range，少數大值會把所有值的步長拉粗；INT 權重每個 output channel 一個 scale。unscaled posit 沒有 range 或 scale，精度是相對的，|x| 接近 1 時最高、離 1 越遠越低（ES 越大涵蓋的範圍越寬，但接近 1 時的分數位越少），所以 posit 對一個值的誤差取決於該值本身的大小，和 tensor 的其他值無關。
- **Quantization Policy 角色提示**：加上「activation 的大小、最大值把 range 拉寬多少，也和 activation 的格式家族有關（INT 每個 tensor 一個 range，posit 沒有）」。
- **診斷資料**：
  - CNN 的 `activation_profile` 新增非零 |x| 的中位數與 99.9 百分位、absmax／p99.9（`mpq_worker.magnitude_stats`，每張圖抽 8,192 個值，固定 seed）。
  - LM 新增 `activation_profile`（PyTorch，有 GPU 時用 GPU）：每個 projection 的輸入與輸出的逐 channel 最大值離散程度、零值比例、同樣的大小統計；DIAGNOSE_RISK 新增 `activation_samples` 參數。
  - 診斷摘要新增 `most_stretched_input_ranges`／`most_stretched_output_ranges`。
  - Runtime 新設定 `auto_diagnose_arguments`：run 開頭的自動診斷就附上 activation 統計（CNN 256 張 wide 圖、LM 2 個 window）。LM 也開啟開頭自動診斷（原本沒有）。
- **實模型檢查**：ResNet18 256 張 5.6 秒、Qwen3 2 個 window 5.9 秒（GPU）。ResNet18 各層輸入 absmax／p99.9 中位數 3.1、最大 4.3；Qwen3 輸入中位數 2.5，但 L2 down_proj 3,272、L26 down 28、L7 down 24，輸出 L2 down 1,487、L27 down 52（與先前研究的 massive activation 一致）。
- **方法上的透明度**：這次修改是看了評估集（ResNet18 aggressive）的 Agent 行為後才做的。修改內容是通用的機制與證據，不含任何實測結論；ResNet18 的小實驗也顯示 posit 在這個設定幾乎沒有增益，所以修改不是為了在 ResNet18 上得到較好的結果。報告時 ResNet18 同時列出 0.36（凍結版，修改前）與 0.37 的結果；Qwen3 aggressive 尚未跑過任何 Agent，仍是乾淨的評估。0.36 的 3 個 run 保留在 `agent_N.prompt036`。

### posit 盲點修正（二）：prompt `agentic-mpq-roles/0.38`（2026-11-29，使用者決定；測試 334 項）

- **0.37 不夠**：0.37 的 agent_1（test 67.96%，G 86%／loss 97%，$0.023）看到了新的診斷資料（開頭診斷成功，摘要列出拉寬最多的 range 4.31／4.19／3.62）和 `posit_vs_int` 說明，但輸出與推理仍然沒有評估 posit。推理顯示它照 run_facts 的「還沒試過的設定」逐項決定下一步（STOCHASTIC、PER_TENSOR、PERCENTILE／MSE／KL、OS_PLUS），而那份清單沒有格式家族；它也因此試了預覽值很差的 STOCHASTIC＋PER_TENSOR。使用者決定停掉 0.37（agent_2 跑到一半中止，標 ABORTED；agent_1 保留為 `agent_1.prompt037`），直接改 0.38。
- **0.38**：run_facts 的 `quantizer_settings` 新增 `weight_format_family`（INT／POSIT）與 `activation_format_family`（CNN：INT／POSIT；LM：INT／POSIT／FLOAT16）。值是池內候選用到的格式家族（`formats.format_family`），所以沒用過的家族會和其他設定一樣出現在 `settings.*.not_tried`。Runtime 的 `_setting_value` 新增 `option_family`，run_facts 把清單值的每個家族都算成「用過」。CNN 預設量化器的 `preview_reference.settings` 也補上兩個家族。
- 預期影響：照 agent 逐項試的習慣，它可能在每個模型都會試一次 posit，在 posit 沒有幫助的模型上多花一兩次預覽或驗證。

### OpenRouter／Alibaba 的 HTTP 429 處理（2026-11-29，使用者決定）

- 03:35 起 Alibaba 斷續回 HTTP 429（OpenRouter 這邊的金鑰沒有速率限制，額度足夠；兩把金鑰結果相同，約 8 分鐘後恢復，之後又斷續發生）。0.38 的 agent_2 在第 5 步遇到 429，原設定只重試 2 次、間隔 5 秒，run 以 BACKEND_FAILED 結束；agent_3 的 probe 也失敗。兩者都是基礎設施問題，移到 `*.backend-failed-*`／`*.probe-failed-*`，不計入結果。
- **啟動器**：probe 失敗會等 1、5、15 分鐘重試，仍失敗就保留成未執行；run 以 BACKEND_FAILED 結束（LLM 後端中途失敗）也移到旁邊、之後重跑，不算 agent 失敗。
- **重試**：評估用的 `pipeline_backend.json` 改為 `request.max_attempts` 8、`retry_policy.backoff_seconds` 12（等待 12, 24, …, 84 秒，約可撐 5.6 分鐘；單次等待受 request timeout 90 秒限制）。原設定保留在 `pipeline_backend.before_20261129_retry.json`。只影響失敗時的處理，agent 看到的內容不變。
- **記帳**：HTTP 429 且沒有任何用量回報的嘗試，標為 `REJECTED_NOT_BILLED`，用量記 0、退回保留額度，LLM 帳本扣 0 元（OpenRouter 不對生成前被限流的請求收費）。原本會扣保留上限（約 $0.013／次），長時間限流會吃掉 agent 的 $0.30 預算。其他 HTTP 錯誤與傳輸失敗仍照原本的保守方式記帳。

#### ResNet18 aggressive：0.36／0.37／0.38 Agent 對照（2026-11-29；`runs/h3_eval_20261128/resnet18_agent_versions.json`）

| 版本 | run | test top-1 | 相對預設（95% CI） | G（錯誤率／loss） | LLM 費用 | 用到的 rounding | 格式家族 | 驗證到壞掉的池 |
|---|---|---|---|---|---|---|---|---|
| 0.36 | agent_1 | 68.12% | +2.95 pp［+1.67, +4.24］ | 90%／94% | $0.031 | NEAREST、STOCHASTIC、ADAROUND | 只有 INT | — |
| 0.36 | agent_2 | 67.92% | +2.76 pp［+1.52, +4.00］ | 85%／67% | $0.015 | NEAREST、STOCHASTIC | 只有 INT | PER_TENSOR 15.8% |
| 0.36 | agent_3 | 68.66% | +3.50 pp［+2.21, +4.79］ | 107%／96% | $0.033 | NEAREST、STOCHASTIC、ADAROUND | 只有 INT | — |
| 0.37 | agent_1 | 67.96% | +2.80 pp［+1.56, +4.04］ | 86%／97% | $0.023 | NEAREST、STOCHASTIC、ADAROUND | 只有 INT | — |
| 0.38 | agent_1 | 68.51% | +3.34 pp［+2.07, +4.61］ | 102%／94% | $0.024 | NEAREST、STOCHASTIC、ADAROUND | 只有 INT | — |
| 0.38 | agent_2 | 66.37% | +1.21 pp［−0.03, +2.44］ | 37%／21% | $0.036 | NEAREST | 只有 INT | PER_TENSOR 0.8% |
| 0.38 | agent_3 | 67.96% | +2.80 pp［+1.55, +4.05］ | 86%／91% | $0.028 | NEAREST、ADAROUND | 只有 INT | — |

- §5.4：0.36 G 中位數 90%（最低 85%）；0.38 G 中位數 86%（最低 37%）。兩個版本都沒有任何一次顯著比預設規則差 → 都通過。
- posit：三個版本、7 次 run 都沒有建過含 posit 的池。0.38 的推理把 POSIT 列為「還沒試過」，但都先試了其他項目，預算用完前沒輪到。ResNet18 上 posit 本來就幾乎沒有增益（posit_check），所以這個設定無法看出修正的效果。
- 重複出現的失敗：照「還沒試過」的清單逐項嘗試，連預覽值極差的池也拿去驗證（PER_TENSOR，預覽為其他池的 14–23 倍）；0.38 的 agent_2 也因此沒有試 ADAROUND，G 只有 37%。
- 分析腳本修正：run 搬到旁邊（例如 `agent_1` 改名為 `agent_1.prompt036`）後，test 報告記的逐樣本檔是舊的絕對路徑，會讀到同位置的新 run。改為讀 run 目錄內對應的檔案（`h3_eval.local_path`），並加上測試。修正前在對話中短暫出現過一次錯誤的對照數字，以本表為準。

### 預覽審查 PREVIEW_REVIEW：prompt `agentic-mpq-roles/0.39`（2026-11-29，使用者決定；測試 338 項）

- **問題**：Agent 照「還沒試過的設定」逐項建池後，幾乎每個池都直接搜尋、編譯、驗證，即使預覽值遠差於最好的池。0.38 agent_2 的推理在第 12、14、15 回合都寫出「preview 11,682 比 842.9 差很多」，仍送出 FULL_EVAL（validation 0.8%）。每次這樣的驗證都花掉一次 full evaluation（共 6 次）、一次編譯和一次 backend 呼叫（共 8 次）。
- **做法**（和 STOP_REVIEW、SEARCH_REVIEW 同一類，只給事實、不禁止）：實驗設定 `preview_review: {"ratio": 3.0}`（CNN、LM）。當 agent 要對某個池做搜尋（RUN_SEARCH 委派或 SOLVE_MILP 等搜尋工具）、編譯（REQUEST_COMPILE）或驗證（REQUEST_FULL_EVAL 委派或 FULL_EVAL），而這個池的 preview_objective ≥ 3 倍「同一模型版本其他已預覽池中最低的」時，Runtime 先回 `PREVIEW_REVIEW`：這個池與最好池的預覽值、倍數、單位，預覽與驗證各量什麼，以及 run 剩下的 full evaluation 與 backend 呼叫次數。不執行、不扣額度；每個池只提醒一次，再送一次（或之後對同一池的動作）就照常執行。沒有預覽的池不審查（例如 CNN 含 posit activation 的池、LM 沒呼叫 PREVIEW_POOL 的池）。RUN_FACTS_PROMPT 加一句說明這個審查。
- **實作**：`Runtime._preview_review`、`_spec_pools`（task_request 指名的池、成本表的池、候選的池，否則 active pool）、`_action_pools`、`_table_pools`；`_search_review` 改用 `_spec_pools`。
- **回推**（ResNet18 7 次 agent 的實際驗證，倍數相對「當時」已預覽的最好池）：會提醒 0.36 agent_1 的兩次 STOCHASTIC（6.5／5.4 倍，validation 61.5%／57.9%）、0.36 agent_2 的 PER_TENSOR（23.4 倍，15.8%）、0.38 agent_2 的 PER_TENSOR（13.9 倍，0.8%），以及 0.37 agent_1 的一個 NEAREST 池（3.5 倍，67.5%）；0.36 agent_3 的 STOCHASTIC（1.9 倍，61.5%）不會被提醒，因為當時最好的池還是 NEAREST。
- 其他：系統提示變長，`test_context_history` 的 APPEND_ONLY 測試把請求上限由 40,000 調為 44,000 字元（測試行為不變）。
- 方法上的透明度：這是看過評估集（ResNet18 aggressive）的 agent 行為後所做的第三次修改（0.37、0.38、0.39）。0.39 之後凍結，不再為 ResNet18 修改；ResNet18 四個版本的結果都照實報告，H3 的乾淨評估以從沒跑過 agent 的 Qwen3 為準。

#### ResNet18 aggressive：0.39 結果與四個版本對照（2026-11-29 15:57–17:10）

| 版本 | 各次 G（錯誤率） | 中位數 | 最低 | 顯著比預設差 | LLM 費用合計 | §5.4 |
|---|---|---|---|---|---|---|
| 0.36 | 90%、85%、107% | 90% | 85% | 無 | $0.080 | 通過 |
| 0.37 | 86%（1 次） | — | — | 無 | $0.023 | — |
| 0.38 | 102%、37%、86% | 86% | 37% | 無 | $0.087 | 通過 |
| 0.39 | 0%、85%、17% | 17% | 0% | 無 | $0.047 | **不通過** |

- 0.39 的三次都沒有觸發 PREVIEW_REVIEW（沒有去驗證預覽差 3 倍以上的池）。
  - agent_1（G 0%）：先試 MINMAX、PERCENTILE、MSE 三種 range，backend 呼叫用完後才建 ADAROUND＋KL 池（預覽 243，最好），沒有預算搜尋，停在預設配置。
  - agent_2（G 85%）：寬格式 NEAREST，沒試 ADAROUND。
  - agent_3（G 17%）：只建 2 個池、驗證 1 次（validation 68.9%）就 ACCEPT，STOP 收到 STOP_REVIEW 後立刻再送 STOP，跑了 438 秒、$0.008。
- 10 次 agent run（四個版本合計）的 G：0%、17%、37%、85%、85%、86%、86%、90%、102%、107%；中位數約 86%，3 次低於 50%。每個版本只有 3 次，版本之間的差異分不出是修改的效果還是 run 之間的隨機差異。
- 主要失敗模式：探索順序（先逐項試 range 等設定、預算用完才輪到預覽最好的 ADAROUND）、過早停止、照清單逐項嘗試。0.39 的預覽審查針對的「驗證預覽極差的池」在這三次沒有發生。

### ResNet18 補跑：0.39 與 0.36 各加 2 次（2026-11-30，使用者決定）

- 使用者決定 0.36 和 0.39 都補，但次數少一點：各補 2 次（各 5 次），交錯執行（0.39 → 0.36 → 0.39 → 0.36）。0.39 是凍結的正式版，0.36 只作消融比較，不拿來挑版本。
- **0.36 profile**：程式已是 0.39、agentic_mpq 沒有 git 歷史，所以加了 `--prompt-profile 0.36`（`cnn-run`；`common_tools.apply_prompt_profile`、`Runtime._prompt` 的文字還原、`cnn_tools(prompt_profile=)`），還原 0.37–0.39 所有 agent 看得到的改動：兩句提示、`posit_vs_int`、開頭診斷的 activation 參數、run_facts 格式家族、`preview_review`、DIAGNOSE 的說明／定義／數值大小欄位與摘要欄位。
- **驗證**：用真實 ResNet18 context 建 0.36 profile 的 Runtime，和 `agent_1.prompt036` 的紀錄比對：四個角色的 prompt hash 全部相同、resolved_config 完全相同（只多 `prompt_profile`）、工具清單與參數相同、第一個 observation 的工具說明 14 項中 13 項相同（READ_EVIDENCE 只是因為新 Runtime 還沒有 evidence 而未列出，原始碼文字未變）。
- 啟動器：`h3_eval run --agents 4 5 --profiles 0.39 0.36`；0.36 的 run 存為 `agent_N.prompt036`。分析以主版本所有 `agent_N` 計算（至少 3 次）。測試 340 項。

#### ResNet18 aggressive：0.39（正式版）與 0.36（消融）各 5 次（2026-11-30 補跑完成）

| 版本 | 各次 G（錯誤率，由小到大） | 中位數 | G ≥ 50% | 驗證到 ADAROUND | 顯著比預設差 | LLM 費用合計 | §5.4 |
|---|---|---|---|---|---|---|---|
| 0.39（正式） | 0%、17%、85%、87%、90% | **85%** | 3／5 | 2／5 | 無 | $0.095 | **通過** |
| 0.36（消融） | 85%、90%、90%、93%、107% | **90%** | 5／5 | 4／5 | 無 | $0.129 | 通過 |

- 補跑的 4 次：0.39 agent_4 G 87%、agent_5 G 90%；0.36 agent_4 G 93%、agent_5 G 90%，四次都顯著優於預設規則，都沒有驗證預覽極差的池，也都沒有試 posit。
- 0.36 與 0.39 平均 G 93% 與 56%，精確置換檢定 p = 0.087：0.36 看起來較穩定，但 5 對 5 的差異在 0.05 水準下不顯著。0.39 的兩次失敗（探索順序把 ADAROUND 排到預算用完之後、只驗證一次就停止）都不是預覽審查造成的（審查沒有觸發）；一個可能但未證實的機制是 0.38 把格式家族加入「還沒試過」的清單，讓 agent 逐項嘗試的項目變多。
- posit：四個版本共 15 次 run 都沒有建過含 posit 的池；ResNet18 上 posit 本來就沒有增益（posit_check）。
- H3 正式結論以 0.39 為準：ResNet18 aggressive 通過（G 中位數 85%，5 次都沒有顯著比預設差）；同時報告 0.36 的消融結果與 0.37–0.39 是看過評估集後修改的歷程。非 LLM 自適應搜尋的 G 是 100%，高於兩個版本的 Agent 中位數。

#### CNN PREVIEW_POOL 重用預覽表的 bug（2026-11-30 修正，0.39 工具修正，不改 prompt）

- 問題：`cnn_tools` 的 PREVIEW_POOL／自動預覽，只要同一 quantizer、同樣本數已有 SQNR 預覽表就直接重用，沒有檢查這張表是否涵蓋新池的所有候選。agent 建了同一 quantizer 但格式較寬的池（例如加了 activation int4／int6）時，預覽失敗並回報 `MISSING_COST`（「57 個池候選沒有成本」）。
- 影響：15 次 ResNet18 agent run 中只有 0.39 agent_5 碰到：第 4 步自動預覽失敗，第 22 步用舊表 SOLVE_MILP 被拒；agent 自行改用別的池繼續，最後 G 90%。0.36 agent_3 紀錄中的 `MISSING_COST` 是 sensitivity 任務「需求未達成」的代碼，與此 bug 無關。0.39 agent_5 的結果照原樣保留（不重跑）。
- 修正：重用條件加上「表中每個 (site, 候選) 都有成本」；不涵蓋時重新計算一張預覽表（與 LM PREVIEW_POOL 的規則相同）。新增測試 `test_a_wider_pool_of_the_same_quantizer_gets_its_own_preview_table`（SINGLE_AGENT runtime）。測試 341 項全部通過。


### 0.40：CNN 單一建池入口 `base_pool_id`（2026-12-01，使用者：「先改完 看評估結果如何」）

起因：knee 的 51kxiz 第 7 步，Agent 在 AdaRound 池（第 6 步）之後想測 MINMAX，但 PROPOSE_CANDIDATE 只能做 NEAREST，於是 rounding 與 range 兩個因素一起改變（預覽 613，對照 AdaRound 池 175.7）。

改動（`agentic-mpq-roles/0.40`，只影響 CNN；H3 仍是 0.39）：
- `cnn_tools.py`：
  - 0.40 只剩 PROPOSE_CANDIDATE 一個建池入口，`rounding` 可用 NEAREST／STOCHASTIC／ADAROUND；QUANTIZE_CANDIDATE 不再註冊。
  - 新參數 `base_pool_id`：從已登錄池的設定出發，只改這次給的參數。設定直接從池本身讀出（`spec_of`：自由 site 的格式、quantizer）。合併規則（`resolved`）：activation 依鍵合併；換 range_method 會丟掉舊 percentile，改回 BASELINE_FIXED 會丟掉 calibration_samples；rounding 用到的 seed／calibration_samples 沿用。搜尋限制出來的子池不能當基準。
  - 重用計畫（`plan_of`）：activation range 在 range 設定相同時沿用；rounded weights 在 rounding、seed、granularity、格式集合（ADAROUND 另加張數與 range）都相同時沿用。ADAROUND 依每層輸入的 INT8 range 擬合，所以 range 一變就重跑。
  - 結果附 `derived_from`、`changed`、`reused`、`recomputed`（附原因）。
  - 預留秒數依計畫：precheck 算好後交給 `seconds_fn`。重跑 ADAROUND 每格式 210 秒，STOCHASTIC 或校準 60 秒，全部沿用 5 秒。上限仍是 630 秒，最低 60 秒，和 0.39 的工具相同。
  - run_facts 只剩一條新池路徑；weight_rounding 拿掉 `requires_tool`；實驗設定加 `pool_base: true`。
- `runtime.py`：
  - `POOL_BASE_EDITS` 改寫 QP 的 prompt、ONE_CHANGE_PRINCIPLE（「以該池為 base_pool_id、只給那個參數」）和 RUN_FACTS_NOTE，只在 `pool_base` 時套用，所以 LM 的 prompt 內容不變。
  - `pool_bases` 記錄每個池的基準。`changes_vs` 先對照宣告的基準池（`against_is: base_pool_id`；基準沒預覽時寫明），run_facts 的池附 `base_pool_id`。
  - TUNE_QUANTIZER 範例預算的「兩個便宜的池」改用最便宜那次呼叫的預留（`_cheapest_view`），0.39 與 0.40 都是 60 秒，範例預算不變（750）。
  - 0.40 時，已有 `changes_vs` 的池被重新登錄或重新預覽，保留第一次建立時的對照。
- 版本與相容：
  - `common_tools.PROFILES` 為 0.40／0.39／0.36。`--prompt-profile 0.39` 重現 H3 版本：兩個建池工具、原本的 prompt 與 run_facts，manifest 記 0.39。
  - `h3_eval.MAIN_PROFILE = "0.39"`：CNN 主版本的 Agent run 一律帶 `--prompt-profile 0.39`，0.40 另存為 `agent_N.prompt040`。
  - RulePolicy 在沒有 QUANTIZE_CANDIDATE、而 PROPOSE_CANDIDATE 提供 `base_pool_id` 時，改用 PROPOSE_CANDIDATE 加 rounding。
  - LM 沒改：仍是兩個工具，prompt 內容與 0.39 相同。
- 測試 345 項：原本 10 個 QUANTIZE_CANDIDATE 測試改用 0.39 profile，另新增 4 個 0.40 測試：衍生、重用與 hold、0.39 profile、規則策略。
  - 「重新登錄保留 changes_vs」的測試確認過：拿掉修正時會重現覆寫。

驗收（51kxiz 情境重放，ResNet18 knee、同樣上限，真的 CPU／GPU worker，不呼叫 LLM；`runs/pool_base_51kxiz_20261201/replay.py`，結果在 `replay.json`）：

| 步驟 | 結果 | 預留／實際秒數 | 預覽 |
|---|---|---|---|
| p0 預設池 | `pool:b0e6284ce8de9557`（與 51kxiz 相同） | 60／13 | 542.17（相同） |
| p1 ADAROUND 512 | 新池（AdaRound 在 GPU 上不保證位元相同，id 和 51kxiz 的 e02a 不同） | 420／255 | 173.4（51kxiz 175.7） |
| p2 以 p1 為基準，只改 `range_method: MINMAX` | rounding 維持 ADAROUND 512；changed＝range_method 與 range 校準張數（1024）；range 重新校準（59 秒），ADAROUND 重跑並附原因（239 秒）；`changes_vs` 對照 p1、只列 1 個設定 | 420／314 | 237.3 |
| c1 以 p1 為基準、不改 | 同一個池（already_registered），兩個元件都沿用 | 5／0 | 173.4（沿用預覽表） |
| c2 以 p1 為基準，加 int6 activation | range 與 AdaRound 權重都沿用，quantizer 相同，只補新候選的預覽表 | 5／26 | 156.7 |

- 單一因素的效果分得出來了：在 AdaRound 上換 MINMAX，預測損害 +37%（173.4 → 237.3）；在 NEAREST 上換 MINMAX 是 +13%（542 → 613，51kxiz）。51kxiz 那次的比較（613 對 175.7）會把 +249% 算在「MINMAX」頭上，其實大部分來自 rounding 被換回 NEAREST。
- 重用省下的時間：加 int6 activation 的池只花 26 秒（全是預覽），不必重跑 AdaRound 的約 240 秒。
- 驗收中發現的 bug：重新登錄同一個池時，Runtime 會把那個池的 `changes_vs` 覆寫成「對照預覽最好的其他池」。重放中 p1 被改成對照 p2。0.40 已修；0.39 行為照舊，保持可重現。
- 還沒做：0.40 的 live Agent run（Agent 會不會用 `base_pool_id`、G 有沒有變）；LM 的單一入口；第 2 步（逐層 range）。

#### 0.40 live：ResNet18 aggressive Agent 3 次（2026-12-01，`agent_N.prompt040`，H3 之外）

腳本 `runs/h3_eval_20261128/compare_040.py`，結果併入 `resnet18_agent_versions.json`。

| 版本 | 各次 G | 中位數 | G ≥ 50% | 顯著優於預設 | 驗證到 ADAROUND | LLM 費用（每次） |
|---|---|---|---|---|---|---|
| 0.40 | 105%、105%、92% | **105%** | 3／3 | 3／3 | 3／3 | $0.021–0.027 |
| 0.39（H3 正式） | 0%、17%、85%、87%、90% | 85% | 3／5 | 3／5 | 2／5 | $0.008–0.03 |
| 0.36（消融） | 85%、90%、90%、93%、107% | 90% | 5／5 | 5／5 | 4／5 | $0.015–0.033 |

- 平均 G 的精確置換檢定：0.40 對 0.39 為 +0.45，p = 0.125；0.40 對 0.36 為 +0.07，p = 0.34。都不顯著（0.40 只有 3 次）。
- agent_1 與 agent_2 的最終配置完全相同：同一組 AdaRound 設定（1024 張）、同一張表，MILP 結果也就相同。
- `base_pool_id` 的使用：15 個池中有 11 個由基準衍生，其中 8 個只改 1 個設定。
  - agent_2：從預設池逐一改 symmetry、PER_TENSOR、ADAROUND、STOCHASTIC，全部是單一改動。
  - agent_3：第一個池就同時改了 ADAROUND 與 PERCENTILE（預覽 751.8）。之後以它為基準只改 range：MSE 246.9、KL 246.2，分出 PERCENTILE 是壞因素，最後選 ADAROUND＋KL（G 92%）。
  - agent_1：有兩個池一次改 3 個設定（PERCENTILE＋SYMMETRIC＋PER_TENSOR，以及再改回來），但 AdaRound 都保留著。
  - 51kxiz 那種「rounding 被迫回到 NEAREST」不再發生：由 ADAROUND 池衍生的池都保留 ADAROUND，除非 Agent 自己指定。
- 三次都在第 3、4 或 18 步建出 ADAROUND 池並驗證；0.39 的兩種失敗模式（AdaRound 排到預算用完之後、只驗證一次就停）這次沒有出現。n＝3，不能歸因於 0.40。
- `bad_validations` 的兩筆（agent_2 0.675、agent_3 0.602）都是驗證當時唯一或最好的池，比較好的池是後來才建的，不是忽略預覽審查。
- 解讀：0.40 是看過 ResNet18 行為後的修改，這 3 次是開發證據，不是 H3 結果。H3 仍以 0.39 為準。若要採用 0.40，依 §4 需重跑 ResNet18 的 Agent，Qwen3 也要先決定用哪個版本。

### 0.41：CNN 逐組 activation range（`activation.overrides`，2026-12-02，使用者：「先做第二步」）

需求：讓 Agent 指定某些層用另一種 range method（例如只有 layer3 用 PERCENTILE 99.9），每層的 W／A 位元仍由 MILP 決定。依賴 0.40：只改 overrides 要從既有池出發（`base_pool_id`）。

改動（`agentic-mpq-roles/0.41`，只影響 CNN；H3 仍是 0.39）：
- `cnn_tools.py`：
  - `activation.overrides`：最多 4 筆，依序套用，後面的覆蓋前面的。每筆是 `{"sites": [...] | "name_prefix": "layer3", "tensor": "input"|"output"|"both"（預設 both）, "range_method", "percentile"?}`。
  - 每個 site tensor 的 method 由 `assignment(spec)` 決定。ResNet18 的 relu_4／8／12 同時是 layerN.0.conv1 與 downsample 的輸入，兩者在同一個 stage，以最後一筆為準。
  - 寫出分層 range 檔 `ranges_layered.json`：
    - 有基準池時，method 沒變的 tensor 直接複製基準池的值（`plan["range_tensors"]`）。
    - 只校準其餘 tensor：`mpq_worker.op_calibrate_ranges` 新增 `plan` 參數（`{tensor: [method, percentile]}`），每個 tensor 用自己的 method。
  - 部分 AdaRound：只重跑輸入 range 有變的 site（`plan["adaround_sites"]`），再與基準池的 npz 合併（`merge_rounded`）。
    - `rounding_config` 記 `refitted_sites` 與 `base_rounded_weights_sha256`。
    - 只改 output 的 override 會整份沿用 AdaRound。
    - 預留秒數：`max(30, ceil(210 × 重跑 site 數／全部 site 數))` 每格式。
  - `resolved()`：移除 overrides 後若沒有任何需要校準的 method，丟掉 calibration_samples。
  - 修了 0.40 的潛在 bug：對稱 BASELINE 分支的區域變數 `base` 遮住了基準池，導致 STOCHASTIC 不沿用。
  - run_facts 與 preview_reference 加 `activation_range_overrides`（預設 []），`changes_vs` 因此能列出 overrides 的改動。
- 一致性靠構造保證：SQNR、BC、OUTPUT_KL、RECON_MSE、HAWQ、DIAGNOSE、AdaRound 的輸入 range、compile 的 `node_formats_env` 都從池的同一份 range 檔讀取（`_quantizer_payload`），worker 會核對 sha。
- 版本：`PROFILES` 為 0.41／0.40／0.39／0.36；0.40 profile 拒絕 overrides；LM 不變。
- 測試 348 項：新增 overrides 分組、參數檢查、STOCHASTIC 基準換 symmetric 三個測試；fake worker 支援 `plan`。

驗收（ResNet18 aggressive，真的 CPU／GPU worker，不呼叫 LLM；`runs/layered_ranges_20261202/accept.py` 跑建池與 compile，`check.py` 讀存檔核對，結果在 `accept.json`）：

| 步驟 | 結果 | 實際秒數 | 預覽 |
|---|---|---|---|
| p0 預設池 | `pool:b0e6284ce8de9557` | — | 858.4 |
| A：ADAROUND | `pool:3ccc77002ac07655` | 260（AdaRound 244） | 246.1 |
| L：以 A 為基準，只加 `overrides: [{name_prefix: layer3, PERCENTILE 99.9}]` | 9／39 個 site tensor 重新校準（20 秒），其餘 30 個沿用；AdaRound 只重跑 layer3 的 5／21 個 site（44 秒），16 個沿用；`changes_vs` 對照 A，只列 overrides 1 個設定 | 81 | 381.1 |
| S＋C：L 的表做 MILP，再 compile | candidate 的 quantizer 是 L 的 | 8 | — |

核對全部通過：
- range 檔：A 與 L 只在 layer3 的 9 個 tensor 不同（9 個是因為 relu_8 由兩個 site 共用）。
- AdaRound npz：鍵相同，layer3 以外的條目逐位元相同。layer3 的 15 筆中 10 筆不同，即 int4／int6 重跑，int8 本來就是 NEAREST。
- SQNR 預覽表：layer3 以外的列完全相同，layer3 的 5 列都變了。
- compile：`node_formats_env` 的 42 個 activation scale／zero point 全部等於用 L 的 range 算出的 `int_qparams`。和 A 不同的只有 layer3 的 5 個 site。compile request 用的是 L 的 range 檔與 AdaRound 檔。
- 驗收腳本本身的兩個 bug（不是 0.41 的 bug）：SOLVE_MILP 回傳 status OPTIMAL 被當成失敗；env 解析把 `a=int8` 切成 `nt8`。已修，核對改由 `check.py` 讀存檔完成。

增益篩檢（同一點，`value.py`，結果在 `value.json`；都是 SQNR 預覽目標值，越低越好，不是 accuracy）：

| 設定 | 預覽 | 對照最佳均一 |
|---|---|---|
| NEAREST 均一：BASELINE_FIXED／MSE／KL | 858.4／861.8／865.7 | 最佳／+0.4%／+0.8% |
| NEAREST 均一：MINMAX／PERCENTILE 99.99／99.9 | 930.8／942.9／1386.3 | +8%／+10%／+61% |
| 離線：每個 stage 選一種 method（6 組，座標下降） | 851.2 | −0.8% |
| 離線：每個 site 選一種 method（21 組） | 838.1 | −2.4% |
| 實建：stage 組合（預設 P99.99，layer1／3 BASELINE，layer4 MINMAX，2 筆 overrides） | 851.2 | −0.8% |
| ADAROUND 均一 BASELINE（A） | 246.1 | — |
| A 為基準，套上同一個 stage 組合 | 242.5（207 秒：22／39 tensor 校準，12／21 site 重跑 AdaRound） | 對照 A −1.4% |

- 離線 MILP 用各 method 自己的表時，6 種都和預覽完全相同，所以組合表的算法是對的。
- 實建的組合與離線組合差 1.5e-5（相對值）。來源是校準的浮點雜訊：組合池只校準 22 個 tensor，forward 輸出的集合不同，相對差約 1e-7，連 MINMAX 也一樣。不是分層邏輯的錯。
- 上界是樂觀的：選擇與評分用的是同一張表，而且是 in-sample。
- 解讀：在 ResNet18 aggressive，逐組 range method 最多改善約 1–2.4% 的預覽。對照 AdaRound 的 −71%，以及均一 method 之間約 ±1%，空間很小，符合 ResNet18 activation 離群值少的觀察（span ratio ≤ 3.5）。這幅度大概低於 1000 張驗證集的 accuracy 解析度，沒有驗證 accuracy。
- 公平性：若採用，規則網格與非 LLM 搜尋也要能用逐組 method，否則 Agent 多了一種基線沒有的工具。

逐 site rounding 的離線檢查（2026-12-02，使用者：「先跑 rounding 的離線檢查」；`runs/layered_ranges_20261202/rounding_offline.py`，用 value_run 的 NEAREST 與 ADAROUND 預覽表，不呼叫 worker，結果在 `rounding_offline.json`）：
- 品質：42 個 AdaRound 擬合條目（21 site × int4／int6）全部比 NEAREST 好。比值 0.08–0.70，中位數 0.34。int8 兩者相同。沒有任何 site 偏好 NEAREST，逐 site 最佳解就是全部 AdaRound（246.1）。
- 只對部分 site 做 AdaRound（貪婪地逐一加入）：16 個非 int8 的 site 每個都有貢獻。
  - 12 個 site：267.0（+8.5%），估計 139 秒。
  - 14 個 site：249.9（+1.6%），估計 163 秒。
  - 全部：246.1，244 秒。
  - 時間以每個擬合約 5.8 秒估計。
- MILP 留在 int8 的 5 個 site（conv1、fc、3 個 downsample）不需要 AdaRound：跳過它們結果完全相同，估計 186 秒（−24%）。
  - conv1 與 fc 在池裡只允許 int8，它們 int4／int6 的 4 次擬合永遠用不到，是工具內部可省的浪費（AdaRound 依全域格式擬合，沒看每個 site 的候選）。
  - downsample 留在 int8 是 MILP 在這個上限下的選擇，換資源點可能不同。
- 解讀：逐組 rounding 對品質沒有空間，省時間也有限且依資源點而定。不建議開放給 Agent；可考慮的只有工具內部只擬合 site 實際能用的格式。
- 換一組 activation range 重做（stage 組合的 NEAREST／ADAROUND 兩個池，`rounding_offline_stage_ranges.py`）：結論相同。42 個條目全部是 AdaRound 較好（比值 0.09–0.74），逐 site 最佳解仍是全部 AdaRound（242.5），部分 AdaRound 的曲線幾乎一樣（12 個 site +8.6%，14 個 +1.6%）。

#### 逐組 range：MobileNetV2 與 EfficientNet-B0（2026-12-02，使用者：「那在其他兩個模型測試看看」）

新 context（`contexts/mobilenetv2_20261202`、`contexts/efficientnet_b0_20261202`，split／seed 與 resnet18_20261113b 相同）：
- `mpq_worker`：
  - PyTorch executor 加 Clip（ReLU6）與 Sigmoid（SiLU、SE）。
  - prepare 在模型的基準 run 沒有訓練 shard 時，改用 ResNet18 run 的。原始影像與模型無關，三個模型的 pool／評估影像相同，1024 張寬校準影像也逐張相同。
  - `configs.json` 改為可選（MobileNetV2 沒有，baseline_reference 為空）。
  - caps 可由 `caps_path` 指定。
- CLI：`prepare-cnn-context --model mobilenetv2|efficientnet_b0 --caps`。
- MobileNetV2 的凍結基準 run 停在打分階段，沒有 caps.json。依同一規則（BC_rep1 自動 frontier）另外計算，寫在 `runs/cnn_contexts_20261202/caps_mobilenetv2.json`：R_min 0.685、knee 0.705、aggressive 0.695。基準 run 本身沒有改動。

range 篩檢（aggressive，NEAREST，`runs/layered_ranges_20261202/value_cnn.py --phase range`，結果在 `value_<model>/value.json`；SQNR 預覽，越低越好，in-sample）：

| | ResNet18 | MobileNetV2 | EfficientNet-B0 |
|---|---|---|---|
| BASELINE_FIXED（預設） | 858.4 | 1414.9 | 1656.5 |
| MINMAX | 930.8 | 1520.7 | 2207.7 |
| PERCENTILE 99.9 | 1386.3 | 1252.6 | 805.2 |
| PERCENTILE 99.99 | 942.9 | 1292.5 | **737.5** |
| MSE | 861.8 | 1346.3 | 1208.7 |
| KL | 865.7 | **1225.9** | 781.5 |
| 最佳均一對照預設 | 0 | −13% | −55% |
| 逐 stage 組合（離線） | 851.2（−0.8%） | 1218.5（−0.6%） | **490.4（−33%）** |
| 逐 site 組合（離線） | 838.1（−2.4%） | 1208.6（−1.4%） | 435.6（−41%） |
| 逐 stage 組合（實建） | 851.2 | 1218.3 | 490.5 |

- 離線 MILP 用各 method 自己的表時，三個模型都和預覽相同。實建與離線的差 ≤ 2e-4（相對值），來自 stage 之間共用的 tensor（stem 輸出、最後一個 block 輸出）只能有一種 method。
- EfficientNet 的組合增益集中在前段，而且可加（單獨改 ≈ 移除時的損失）：conv_stem 改 P99.9 −111、blocks.0 改 KL −81、blocks.1 改 P99.9 −28、blocks.6 改 BASELINE −26，其餘 < 1。
- MobileNetV2 的組合增益 < 1%（最大是 blocks.6 −3.3、blocks.1 −2.5），和 ResNet18 一樣沒有空間。不過均一 method 很重要（預設 → KL −13%）。
- 還沒驗證 accuracy：EfficientNet 的全 INT8 只有 44.4%，activation 量化本來就是主要損害，所以預覽的大幅改善可能是真的，但需要用驗證集確認。

EfficientNet-B0 accuracy 驗證（aggressive、NEAREST，驗證集 1000 張；`eval_effnet.py`，結果在 `eval_effnet.json`）。每個池用自己的 SQNR 表做 MILP，再 native compile、完整評估。組合是用 10 張校準影像的預覽選出來的，所以驗證集對這個選擇而言是 out-of-sample：

| 配置 | 預覽 | top-1 | loss | 格式（int4／int6／int8） |
|---|---|---|---|---|
| FP32（基準 run 參考） | — | 79.9% | 0.901 | — |
| 全 INT8，固定 A8 range（基準 run 參考） | — | 46.0% | 2.71 | — |
| 預設 BASELINE_FIXED | 1656 | 30.7% | 3.687 | 63／14／5 |
| 均一 PERCENTILE 99.99 | 737 | 72.5% | 1.355 | 60／17／5 |
| 逐 stage 組合（overrides） | 490 | 73.8% | 1.281 | 62／14／6 |

配對差（bootstrap 95% CI，10000 次）：
- P99.99 − 預設：top-1 +41.8 pp [38.5, 45.2]，loss −2.33 [−2.46, −2.21]。
- 組合 − 預設：top-1 +43.1 pp [39.9, 46.4]。
- 組合 − P99.99：top-1 +1.3 pp [−0.5, +3.2]（不顯著，53 對 40 張），loss −0.074 [−0.114, −0.034]（顯著）。

- 預設配置的結果與基準 run 的 SQNR aggressive 相同（30.7%、3.687），新 context 重現了基準 pipeline。
- EfficientNet 的主要損害來自固定的 A8 range：只換成均一 P99.99，aggressive 就從 30.7% 升到 72.5%，比基準 run 用固定 range 的全 INT8（46.0%）還高。基準 run 各方法之間的比較仍公平（共用同一組 range），但絕對數字被 range 拖低了。
- 逐 stage 組合在 range 之上再改善：loss 顯著（−0.074，約是 P99.99 與 FP32 間 loss 差的 16%），top-1 +1.3 pp 不顯著。預覽排序與 accuracy 排序一致，但預覽 −33% 只對應很小的 accuracy 變化。
- 只驗證了一個資源點，而且是 NEAREST；AdaRound 上的效果還沒測。

EfficientNet-B0 的 AdaRound 批次（`value_cnn.py --phase rounding`，接續同一個 runtime；accuracy 在 `eval_effnet_adaround.json`）：
- AdaRound 池以均一 P99.99 池為基準：預覽 737.5 → 618.1（−16%；ResNet18 是 −71%）。AdaRound 實際 471 秒，預留 420 秒（2 格式 × 210 秒，依 ResNet18 定的），82 個 site 的模型會稍微超過。
- 逐 site rounding：
  - 164 個擬合條目中 15 個是 AdaRound 比 NEAREST 差，多是 depthwise 與 SE 層，最差 2.15 倍（blocks.1.0.conv_dw int6）。比值中位數 0.77（ResNet18 是 0.34）。
  - 每層自選 rounding：615.5，對照全 AdaRound −0.4%，有 7 個 site 選 NEAREST。
  - 只對部分層做 AdaRound：6 個 site 就在 10% 內，29 個在 2% 內，49／80 個在 0.1% 內。
  - 跳過 MILP 留在 int8 的 5 個 site：結果相同。
  - 結論同 ResNet18：逐層 rounding 沒有實質空間。
- 逐 stage 組合套到 AdaRound 池：預覽 618.1 → 381.2（−38%）。重算 58／157 個 tensor、AdaRound 重跑 31／82 個 site，363 秒。

| 配置（aggressive，驗證集 1000 張） | 預覽 | top-1 | loss |
|---|---|---|---|
| NEAREST＋P99.99 | 737 | 72.5% | 1.355 |
| NEAREST＋逐 stage 組合 | 490 | 73.8% | 1.281 |
| ADAROUND＋P99.99 | 618 | 75.8% | 1.160 |
| ADAROUND＋逐 stage 組合 | 381 | 75.2% | 1.116 |

配對差（bootstrap 95% CI）：
- AdaRound＋P99.99 − NEAREST＋P99.99：top-1 +3.3 pp [1.5, 5.2]，loss −0.196 [−0.238, −0.154]，都顯著。
- AdaRound 上組合 − P99.99：top-1 −0.6 pp [−2.3, +1.2]（不顯著），loss −0.044 [−0.079, −0.009]（顯著）。
- AdaRound＋組合 − NEAREST＋組合：top-1 +1.4 pp [−0.5, +3.3]，loss −0.165 [−0.202, −0.127]。

EfficientNet 各因素的大小：均一 range method（+41.8 pp）≫ AdaRound（+3.3 pp）> 逐 stage range（loss −0.04～−0.07 顯著，top-1 不顯著）> 逐層 rounding（預覽 −0.4%）。

#### 三模型 live 先導前的準備：第 1、2 步（2026-12-02，使用者：「好，先做第 1、2 步」；交接文件 `reports/cnn_pilot_041_20261202.md`）

第 1 步，資訊對齊：
- 兩個新 context 補 `fp32_validation.json`（`runs/cnn_contexts_20261202/fp32_validation.py`，onnxruntime CPU）。同一支腳本重算 ResNet18：top-1 相同，loss 差 2e-8。EfficientNet 79.9%／0.9006（與基準 run 的 FP32 相同），MobileNetV2 75.8%／1.082。
- ResNet18 的 `default_preview.json` 只有 knee 點，所以 aggressive 下三個模型都沒有預設預覽參考，不需補。
- overrides 說明的 name_prefix 範例改由 context 產生（`_stage_example`：依出現順序的中間 stage）。ResNet18 仍是 layer3，文字逐字相同；EfficientNet／MobileNetV2 是 blocks.4。

第 2 步，工具 smoke test（`runs/cnn_contexts_20261202/smoke.py`，不呼叫 LLM，SINGLE_AGENT，aggressive，22 個工具各呼叫一次）：
- 第一輪失敗與修正：
  - `OS_PLUS` 在 depthwise 層失敗：scale／shift 以 `reshape(1, -1, 1, 1)` 乘到權重的輸入 channel 維，grouped conv 的權重是 [C_out, C_in/groups, k, k]。
    - 新增 `_per_weight_channel`：groups=1 保留原本的廣播（ResNet18 不變），grouped 時改用 gather。搜尋（torch）與改寫模型（numpy）都改。
    - 隨機 depthwise、depthwise ×2、groups 4、groups 1 的 conv，FP32 等價誤差 ≤ 4e-14。
    - 修正後 EfficientNet 一個 depthwise 層的輸出誤差 1.37 → 0.10。
  - `USE_HAWQ` 在 EfficientNet 上 OOM：64 張整批做 create_graph。
    - 改為依基準 run 的每模型設定分批（`hawq_batch`：EfficientNet 16，其他模型整批，走原路徑）；每批按占比加權，是同一個平均 CE 的 Hessian。
    - MobileNetV2 整批與每批 16 張（同一組 probe）的 trace 相對差中位數 1.3e-4、最大 5.5e-3。同設定重跑是 2e-7，所以這個差來自 TF32 卷積在不同 batch 大小下的演算法差異，遠小於 Hutchinson 的抽樣誤差。
- 其餘失敗是 smoke 腳本的參數或順序，不是工具問題：3 個工具缺 `calibration_samples`；OS+ 改了模型版本後舊池被擋；OS+ 後建池需要指定 range method（固定 range 不涵蓋轉換後的模型）。這些是刻意的契約，ResNet18 也一樣。
- 修正後：EfficientNet 22／22、MobileNetV2 22／22 通過（EfficientNet 的 ADAROUND 用當天 rounding 批次的實測）。測試 348 項通過。

實際秒數對照預留（只列超過預留的）：

| 動作 | 預留 | MobileNetV2 | EfficientNet |
|---|---|---|---|
| PROPOSE_CANDIDATE（需校準的 range method） | 60 | 143–145 | 177–179 |
| PROPOSE_CANDIDATE（ADAROUND，2 格式） | 420 | 338 | 471–500 |
| USE_HAWQ（64 張，100 probe） | 120 | 636 | 575 |

其他工具都在預留內：BC 44／300、REFRESH_SENSITIVITY 97／120、PREVIEW_POOL 55／150、FULL_EVAL 24／300（EfficientNet）。第 3 步（預留秒數依模型估算）待使用者決定。

#### 第 3 步：就緒檢查與每模型的預留秒數（2026-12-02，使用者：「好，照這個做」）

新模型的流程：建 context → `check-cnn-context`（不用 LLM）→ Agent run。

- `readiness.py`／CLI `check-cnn-context --context --output [--report-only]`：
  1. 工具 smoke：經過 Runtime（SINGLE_AGENT、0.41 工具）把便宜的工具各呼叫一次，回報失敗，並標出實際秒數超過固定預留的工具。
  2. 縮小版量時間（直接呼叫 worker，順便確認 worker 在這個模型上能跑）：
     - 一次完整 KL 校準；
     - AdaRound 單一格式 50 與 100 次迭代，線性外推到 1000 次；
     - HAWQ 在 10 與 64 張下各跑 2、4 個 probe，拆成固定開銷＋每個 probe。
  3. 寫 `timing_profile.json` 到 context：`predicted` 是外推值，`holds` = 1.2 × predicted；另記錄 GPU／CPU，換機器要重量。
- `cnn_tools`：`CNNContext.timing_profile()` 讀時間檔並核對模型 sha。有時間檔時：
  - 校準與 AdaRound 的預留相加；
  - AdaRound 每格式用時間檔的值；
  - HAWQ 依張數（10 到 64 線性內插）與 probe 數計算；
  - PROPOSE／HAWQ 的上限跟著放大；
  - 說明文字改為這個模型的時間。
  沒有時間檔時一切照舊：ResNet18 在 0.41 與 0.39 下，所有工具說明與預留上限都和修改前逐字相同（逐一比對）。
- 測試 350 項（新增：時間檔決定預留與說明；其他模型的時間檔被拒絕）。

就緒檢查結果（`runs/cnn_contexts_20261202/readiness_<context>/readiness.json`）：三個模型都 ready，沒有失敗，也沒有工具超過固定預留。外推值與當天的完整實測比較：

| | EfficientNet 外推／實測 | MobileNetV2 外推／實測 | ResNet18 外推／實測 |
|---|---|---|---|
| KL 校準 | 151／≈152 | 135／≈135 | 61／≈60 |
| AdaRound int4＋int6 | 529／471 | 370／338 | 259／244–255 |
| HAWQ 64 張、100 probe | 578／575 | 636／636 | 27／28（基準 run） |
| 寫入的預留（校準／AdaRound 每格式／HAWQ 64·100） | 185／320／694 | 165／225／764 | 不寫（報告：75／160／33；固定值 60／210／120） |

- AdaRound 的外推偏高約 10%：每層收集輸入的開銷被每個格式各算一次。作為預留是保守的。
- ResNet18 量到的值與固定常數接近（校準）或低於常數（AdaRound、HAWQ），所以維持常數，和既有結果可比。

### 0.41 三個 CNN 的 live 先導（2026-12-02 22:28 → 12-03 00:02，使用者：「好，開始跑」）

依 `reports/cnn_pilot_041_20261202.md` 執行：FOUR_AGENT、COMPACT、BOUNDED、aggressive、`qwen/qwen3.7-flash`（Alibaba）、`budgets_cnn.json`，各一次。輸出在 `agentic_mpq/runs/cnn_pilot_041_20261202/<模型>/`。三次 probe 都 VERIFIED，manifest 是 `agentic-mpq-roles/0.41`，沒有金鑰。預留秒數依模型送到 Agent：說明文字是 EffNet「185 s a calibration」、mbv2「165 s」，ResNet18 沿用固定文字。

| | EfficientNet-B0 | MobileNetV2 | ResNet18 |
|---|---|---|---|
| 最後 ACCEPT | NEAREST、BASELINE_FIXED、W int4/6/8、A8（= 預設） | ADAROUND、BASELINE_FIXED、W int4/5/6/8、A8 | NEAREST、BASELINE_FIXED、W int4–8、A int4/6/8 |
| validation top-1／loss | 30.7%／3.687 | 67.7%／1.544 | 71.8%／1.244 |
| test top-1／loss／G | — | — | 67.92%／1.365／85% |
| 完整驗證／建立的池 | 2／5（另 1 次 NO_FEASIBLE 被拒） | 3／4 | 3／5 |
| base_pool_id／overrides | 有（4 次）／無 | 有（2 次）／無 | 有（3 次）／無 |
| tool_seconds／walltime／API | 417／975 s／$0.023 | 1366／1976 s／$0.026 | 1502／2230 s／$0.029 |
| STOP 原因 | backend_calls 8/8 | backend_calls 8/8 | backend_calls 8/8 |

- **EffNet**：唯一試過的 range 方法是 MINMAX（預覽 2208，比預設 1656 差），之後 Agent 就認定 BASELINE_FIXED 較好。其餘預算花在 STOCHASTIC／PER_TENSOR 三個池（預覽 1927／16064／29505）。驗證了 STOCHASTIC 池，得 24.3%。PERCENTILE／KL／MSE 都沒試。離線參考：P99.99 預覽 737，NEAREST 驗證 72.5%。runtime 的預覽和離線值逐位相同（1656.47、2207.71）。
- **mbv2**：
  - 第一個池是 MINMAX NEAREST（預覽 1143），驗證 51.3%，ACCEPT。接著對同一個池再解一次 MILP，得到同一個候選，浪費 1 次 backend call。
  - 建了 ADAROUND 池（沒指定 base，range 回到 BASELINE_FIXED；預覽 763），驗證 67.7%（+16.4 pp，11.5 SE），ACCEPT。
  - 之後兩個池的預覽都比現任差：STOCHASTIC＋KL（同時把 ADAROUND 換掉，KL 的效果分不出來）1772，SYMMETRIC 787。仍驗證了 SYMMETRIC，得 66.7%。
  - ADAROUND＋KL 單獨的組合沒試。目前沒有同條件的 accuracy 參考（待補）。
- **ResNet18**：
  - 第一個池就是寬格式 NEAREST（預覽 348），驗證 71.8%，ACCEPT。
  - 接著建 ADAROUND＋SYMMETRIC，沒指定 base，格式退回 W int4/6/8、A8（預覽 273.5），驗證 71.3%（−0.6 SE）。
  - 再試 STOCHASTIC＋PER_TENSOR＋MINMAX（14236）、PERCENTILE 99.9（538）。SEARCH_REVIEW 指出 MSE／KL 還沒試，於是建 MSE 池（268.9），驗證 70.7%。
  - ADAROUND＋寬格式（= tuned 規則 `grid_wwide_awide_adaround`，G 100%）沒有組合起來試。
  - 最後採用的配置和規則格 `grid_wwide_awide_nearest` 完全相同（allocation 一致，test 相同）。對照：0.40 三次 G 105／105／92%，0.39 中位數 85%。
- **跨模型重複的失誤**（依 n=1 規則算流程問題）：
  1. 三次的 STOP 原因都是 backend_calls 8/8 用完（0.40 的三次 ResNet18 也是）。同時 tool_seconds 只用了 8–28%，完整驗證只用了 2–3／6。原因是每個新池要花 2 次 backend call：PROPOSE 的自動預覽解一次 MILP，SOLVE_MILP 再解一次，得到的配置和預覽相同。
  2. 建新池時常把已確認有效的設定弄丟，或一次改好幾項：沒指定 base 時設定退回預設（ResNet18 失去寬格式，mbv2 失去 MINMAX／int7）；多項同時改的例子有 EffNet STOCHASTIC＋PER_TENSOR、mbv2 STOCHASTIC＋KL、ResNet18 STOCHASTIC＋PER_TENSOR＋MINMAX。三個模型都出現。
  3. range 方法試得很少，三次都沒用 `activation.overrides`。EffNet 損失最大：只試了 MINMAX。

### 0.42：預覽即候選、現任池為預設基礎（2026-12-03，使用者：「好，照這兩點改」；prompt `agentic-mpq-roles/0.42`，測試 352 項）

針對 0.41 先導裡三個模型都出現的兩個失誤（見上節）。H3 仍以 0.39 為準，0.42 是 H3 之後的開發版本。

1. **自動預覽的配置直接登記成候選**（config `preview_candidates`）。
   - PREVIEW_POOL（含 PROPOSE 的自動預覽）本來就在池的 SQNR 表上解一次 MILP。現在 Runtime 把這個配置照 SOLVE_MILP 的檢查方式登記成候選，結果帶 `candidate_id`／`new_candidate`；`found_by` 記 `via: PREVIEW_POOL`。
   - 之後在同一張表上 SOLVE_MILP，回傳的是同一個候選（`new_candidate: false`）。
   - 新池從建立到完整驗證只花 1 次 backend call（原本 2 次）。run_facts 的 `new_pool_via_PROPOSE_CANDIDATE` 路徑改為 PROPOSE → 編譯 → FULL_EVAL，共 8 步。
   - 任務的 targets 若不涵蓋全部 site，就不登記候選，結果改寫明 `candidate_not_registered`，預覽照常。
2. **沒給 `base_pool_id` 時以現任配置的池為基礎**（config `incumbent_base`）。
   - 有現任配置時，PROPOSE_CANDIDATE 沒給 `base_pool_id` 就以現任候選所屬的池為基礎；若那是搜尋限制池，則取它的原始池；屬於舊模型版本時不套用。結果加上 `base_rule`。
   - `base_pool_id: null`，或還沒有現任配置時，從預設設定開始。
   - 「和基礎池相比改了哪些設定」（`changes_vs`，含「一次改多項」提示）在 0.40 就有。0.41 的 trace 顯示 Agent 有收到但沒理會，這次不改。
- 說明文字：PREVIEW_POOL、PROPOSE_CANDIDATE 的工具說明；Coordinator（與變體無關，不提 RUN_SEARCH）與 Quantization Policy 的 prompt；run_facts note。
  - 在 ResNet18 與 EffNet context 上逐字比對：0.41 與 0.39 的工具說明、prompt、預留秒數都和修改前相同（0.41 的 config 只多了 `prompt_profile` 標籤）。
  - 0.42 只多了上述幾處。
- **規則式 policy 不套用**：`run_cnn(rule=True)`／`rule_config()` 拿掉 `AGENT_ONLY_CONFIG`。規則網格與非 LLM 搜尋的池與候選和先前相同。用 CNN context 跑規則式 policy 的測試也改經 `rule_config`：先前有一個測試在 Agent config 下會隨暫存路徑時好時壞。
- `--prompt-profile 0.42`（預設）／`0.41`／`0.40`／`0.39`／`0.36`；`check-cnn-context` 改用 0.42。
- 端到端檢查（不用 LLM；ResNet18 真實 context、aggressive、SINGLE_AGENT；`agentic_mpq/runs/check_042_20261203/e2e.py`，結果在 `e2e.json`）：
  - `PROPOSE_CANDIDATE {}` 只花 1 次 backend call，就登記了候選 `cfg:0428dd6bb145c5bb12ca`。它的配置和 H3 規則格 `grid_wdefault_adefault_nearest` 相同。
  - 不經搜尋直接編譯、FULL_EVAL：validation 67.5%（= H3 的值），可以 ACCEPT。
  - 再送 `{"activation": {"symmetry": "SYMMETRIC"}}` 不給 base：結果為 `derived_from` = 現任池、`changes_vs` 只有 activation_symmetry、附 `base_rule`。改送 `base_pool_id: null` 則從預設開始。
  - 3 個池加 1 次驗證共用 3 次 backend call、195 tool_seconds。
