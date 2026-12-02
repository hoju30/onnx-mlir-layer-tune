# Transformer／MoE 擴充審查（2026-11-14）

**修正後狀態：同日再次審查，以下 5 類問題已通過複查，可結案。** 下文保留第一次審查的問題與重現條件；本次驗證見文末「修正後複查」。研究範圍與 live 驗證的限制仍然適用。

本次唯讀審查程式、執行離線測試與小型重現，核對已存在的完整模型報告；沒有修改程式、呼叫付費 API、下載模型或重跑大型模型。此檔可交由 Claude 作為修正清單。

## 結論

擴充已具備可運作的 Qwen3-0.6B 與 OLMoE-1B-7B 主流程，並有真實模型 rule-policy 紀錄；不是只有 mock adapter。但還有 3 類 P1 與 2 類 P2 正確性問題，不能據此宣稱所有工具及研究驗證均已完成。

目前支援的是這兩個特定架構／執行後端；CLI 的 `--model` 名稱本身不會自動產生其他 Transformer 或 MoE 的 adapter。

## 已核對的執行證據

| 項目 | Qwen3-0.6B | OLMoE-1B-7B |
|---|---|---|
| 搜尋位置 | 196 個 q/k/v/o/gate/up/down projection | 3051 個有 calibration coverage 的 expert projection；另 21 個 UNKNOWN 固定 BF16／FP32 |
| 執行後端 | ONNX_MLIR_NATIVE，FP32＋QDQ constants | TORCH_STREAMED_QDQ，逐層載入 checkpoint |
| 已保存完整流程 | BC → 2 個 MILP 配置 → 執行驗證 → validation → ACCEPT → STOP → test | 同左；正式品質使用候選自身的 DYNAMIC_SELF 路由 |
| validation | 32 窗口，4064 targets；NLL 3.411691 | 32 窗口，4064 targets；NLL 2.361062 |
| test | 64 窗口，8128 targets；NLL 3.621772，PPL 37.403794 | 64 窗口，8128 targets；NLL 2.343781，PPL 10.420566 |
| policy | RULE_POLICY，沒有呼叫 LLM | RULE_POLICY，沒有呼叫 LLM |

來源：`agentic_mpq/runs/lm_rule_qwen3_20261114/{evaluation_report,test_report}.json`、`runs/moe_rule_olmoe_20261114/{evaluation_report,test_report}.json`。

其他已確認事項：

- NLL 使用總 next-token CE／總 targets，PPL 使用 exp(NLL)，沒有平均各窗口 PPL。當前資料為固定 128 tokens、無 padding，每窗口 127 targets。
- 兩組 context 的 validation／test 文章 content hash 交集皆為 0，各為 32／64 篇。原始 calibration 沿用 WikiText-2 validation，validation／test 由排除歷史文章的 WikiText-103 train 抽樣。
- Qwen3 native／HF FP32 evaluator 已有 32 窗口對照，最大逐窗口 NLL 差約 3.13e-6。
- OLMoE M0 紀錄的 streamed／reference 最大逐窗口 NLL 差約 2.12e-7；固定當次路由的重播相同；量化器檢查有實際數值結果。
- MoE 明確使用 corrected=True；UNKNOWN coverage 未當成零成本；正式品質要求 DYNAMIC_SELF；fixed-route 評估只提交 evidence。
- Runtime 已檢查 backend／artifact kind，以及成本表 reference routes；prompt 0.9 由 experiment observation 傳入 family／metric／backend／route 資訊。

## 需修正的問題

### 1. P1：Qwen3 的 BC 建表與實際推論可能使用不同 activation ranges

位置：`src/agentic_mpq/lm_worker.py:334`、`:393`、`:474`；`lm_tools.py:339`。

`_spec(request,n)` 取前 n 個校準窗口，`_native_bc()` 呼叫舊 `run_native_bc_pipeline.native_tables()`。舊函式在 `run_native_bc_pipeline.py:433` 重新收集該 prefix 的 min/max，再用新 ranges 計算 activation error。候選 compile 則使用 context／OS+ 版本已固定的 ranges。

正常工具允許 `calibration_samples=2/4/10`。當 prefix 的 min/max 與固定 ranges 不同，BC 的 C 項是在估另一個 activation 量化器；結果仍標上原 pool 的 quantizer_id。`ranges_vs_context_max_rel` 目前只回報，沒有阻止不一致的表登錄。

影響：Search 的成本排名可能偏離實際部署配置；縮小校準樣本不再只是降低估計精度，也偷偷改了量化器。

修正方向：errors pass 應明確注入 pool 固定 ranges；若刻意重新校準，建立新的 quantizer／pool，讓 compile 使用同一設定。加入 prefix ranges 與完整 ranges 故意不同的數值回歸。此問題由程式路徑確認；本次沒有重跑昂貴 native 建表，也未證明現有完整 10 窗口報告受影響。

### 2. P1：候選池可行性檢查錯把「最小 size 的配置」當成唯一資源下界

位置：`src/agentic_mpq/common_tools.py:58`，由 `SELECT_CANDIDATE_POOL` 的 `:87` 與 `SELECT_SEARCH_SCOPE` 的 `:106` 使用。

目前逐 site 選最小 size，再檢查該配置的 BOPs。weight×activation 候選存在兩項資源取捨，最小 size 的配置可能不是最小 BOPs 的配置。

已用小型配置重現：

| 候選 | size | BOPs |
|---|---:|---:|
| int4+f16 | 50 | 64 |
| int6+int8 | 75 | 48 |

上限 size≤75、BOPs≤56。第二個候選經 `validate_allocation()` 為 valid=True，但保持該 site 自由的 `SELECT_SEARCH_SCOPE` 仍得到 INFEASIBLE_POOL。縮減 pool 的動作也受相同 helper 影響。

修正方向：快速檢查分別計算每項資源的獨立必要下界；只有下界超限才能提前拒絕。兩個下界都未超限不代表必然可行，後續交由正式求解器判定，或直接做真正可行性求解。

### 3. P1：模型／執行產物記錄了依賴 hash，但沒有完整驗證，部分 cache identity 也不完整

Dense 位置：`lm_tools.py:105`、`lm_worker.py:70`、`:80`、`:312`、`:419`。

LMContext 主要驗證 context.files 的 graph／ranges／tokens；原始 ONNX、external data、HF checkpoint 的 hash 雖記錄在 model metadata，未在工具開始完整核對。OS+ 版本 `_version()` 只查 onnx／ranges／scales，忽略已記錄的 onnx_data_sha256；`_model_key()` 只取 ONNX protobuf hash。

小檔重現：改 `model.onnx.data` 後 `_version()` 仍成功；相同 protobuf、不同 external weights 得到相同 model cache key。可能混用舊 BC／imported IR 與新權重。

MoE 位置：`moe_worker.py:798`、`:829`、`:914`。

Manifest 有 checkpoint／ranges／code hashes，但 `_manifest()` 只驗 manifest JSON 自身。evaluate 從目前 context 重新取 checkpoint／ranges，未核對其是否仍對應已驗證的 manifest；refresh／fixed-route 路徑也有此缺口。

已重現：保持 manifest 與其 SHA 不變，修改 checkpoint bytes 與 ranges；只 mock 模型運算，呼叫真正 op_evaluate() 仍成功，而且讀取修改後的來源。

修正方向：以包含所有實際 external-data 檔／checkpoint shards／config 的完整 model digest 識別模型；工具開始驗證依賴，並以相同 digest 建 cache key。MoE 必須在執行前核對 manifest 所綁的 context、checkpoint、ranges、code 與 route policy；不能僅增加 metadata。

### 4. P2：held-out 指令可把 run A 與 context B 錯接，仍寫成功報告

位置：`lm_tools.py:529`、`moe_tools.py:463`。

兩個 evaluate_test() 都檢查 run 已結束、有 incumbent、未寫過 test_report，但不核對 run 保存的 context_ref.json 或 state.config.datasets.test。

已分別用兩組臨時 contexts、假 worker 及小型 MILP run 重現：run 的 test dataset 是 toy:test，傳入另一個 context 的 DIFFERENT-CONTEXT:test 後仍成功，並寫出後者的 dataset_id。

影響：使用者把 `--context` 指到同 shape 的其他資料或模型，就可能靜默產出不屬於原實驗的最終報告。

修正方向：在 worker 呼叫前核對原 context digest、model digest、test dataset／token manifest 與執行產物；不一致直接拒絕。

### 5. P2：MoE 宣告缺 range 可用 Posit／FP16，但真 worker 仍無條件讀 range

位置：`moe_tools.py:210`、`moe_worker.py:809`、`:684`；重用函式 `run_olmoe_search_final.py:299`。

make_moe_pool() 對 has_ranges=False 的 site 保留 p8e1／f16；compile config_checks() 也只要求 INT activation 有 ranges。但 quantized_layer() 對所有非 FP32 activation 建 hook 時都讀 ranges[key][slot]。BC 的 C 項也無條件讀 ranges[name][slot]。

已用完整三個 projection、空 ranges 的小型配置重現：p8e1／f16 都通過 config_checks，實際 hook 建立卻 KeyError('L0.E0.gate_proj')。現有完整 ranges 的 OLMoE run 不一定受影響；問題會在缺 range 或外部 reference 不完整的 context 觸發。

修正方向：Posit／half 的數值路徑不應要求無用的 INT ranges；BC 應只計算 pool 真正需要的 activation 格式，並為 INT 做必要的 range 檢查。若暫時無法支援，應在 precheck 明確拒絕，避免耗時建表後才失敗。

## 已知限制與後續風險

- 現有完整模型報告均為 rule policy，尚不能證明 Claude 會正確自主選工具，或證明 FOUR／THREE／SINGLE 的比較結果。需要同資訊、同預算的 live pilot 與後續多 seed 比較。
- Qwen3 有 BC、GPU SQNR、HAWQ、AdaRound、scale-only OS+；MoE 有 BC、BC refresh、fixed-route 診斷，但尚無 SQNR／HAWQ／OS+／AdaRound adapter，工具會隱藏。這是明示範圍限制。
- HAWQ 的 Qwen3 現有量測有 40–45／196 個負 trace，兩 seed 排序相關約 0.94，但與 BC int4 成本相關僅約 0.04。這是估計器假設／適用性風險，不能當成程式 bug，也不代表應自動移除 HAWQ。
- Qwen3 OS+ 是只有 scale 的等價轉換；現有 111／112 組局部目標改善，但沿用原 BC knee 配置後 validation NLL 變差約 +0.0185。轉換後需重建 pools／tables／search，不能把局部改善直接當成完整品質提升。
- 32 篇 selection validation／64 篇 test 適合工程 pilot；反覆試多工具容易對 selection set 過度選擇，正式研究應預先固定比較與 held-out 使用規則。
- 搜尋 bytes／BOPs 是指定 projection 範圍的理論值。MoE UNKNOWN 固定儲存與非 expert 權重另列；BOPs 是 calibration dispatch proxy。32 validation 窗口的 actual dispatch 總量不能直接與 10 calibration 窗口總量比較，需先統一窗口／token 數與計算範圍。
- Native FP32＋QDQ 與 Torch QDQ 目前均不能作 packed low-bit 儲存、低位元 kernel 或加速的證據。
- 自訂外部 calibration_tokens 目前缺完整 article provenance／exclusion；不同 sample ID 前綴不足以證明與 validation 隔離。當前預設資料有明確來源，這個缺口主要影響自訂資料入口。
- evaluator_check／M0 的差值報告需要閱讀；目前沒有完整的統一容差失敗規則，也不是每個 run 的強制前置門檻。

## 本次驗證與交接順序

在 onnx-mlir 與 HTQ 兩個 venv 分別執行：

```text
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src <venv>/bin/python -m unittest discover -s tests
Ran 161 tests — OK
```

這是相同 161 項測試在兩個環境通過，不是 322 個不同案例。新 adapter 測試主要使用 FakeLMWorker／FakeMoEWorker；完整模型數值證據來自既存報告，本次沒有重跑。

建議 Claude 先修 1–3 的量化／搜尋／產物正確性，再修 4–5 的測試隔離及缺 range 路徑。增加能重現上述失敗的最小回歸後，重跑離線測試及受影響的真實數值對照，最後再進行 live pilot。

## 修正後複查（2026-11-14）

結論：本次針對上述 5 類問題核對實作、重跑回歸及必要的小型數值檢查，未發現原問題仍可由正常工具路徑觸發。

| 原問題 | 複查結果 |
|---|---|
| BC ranges 與實際量化器不一致 | errors build 前注入固定 ranges；新 cache key 帶 `fixed-ranges-v1`，不重用修正前快取。已獨立執行 tiny Qwen3 的真實 native BC 驗證，見下文。 |
| 候選池錯誤判定不可行 | size／BOPs 改用各自的必要下界；原取捨案例通過，下界超限仍拒絕。 |
| 模型與產物完整性 | Dense worker 入口核對 ONNX／external data 或 HF checkpoint；OS+ external data 納入驗證與模型快取鍵；新 native 產物的 library／constants digest 傳入評估。MoE worker 入口核對 checkpoint，manifest 在模型運算前核對 context／ranges／code／route policy。 |
| held-out context 錯接 | LM／MoE／CNN 共用 `check_run_context`。LM 新回歸通過；另獨立重跑 MoE 錯 context 案例，得到 CONTEXT_MISMATCH，worker 未被呼叫、沒有產生 test_report，使用原 context 則成功。 |
| MoE 缺 ranges 時 Posit／half 失敗 | forward 與 refresh 的 quantized_layer 都接上 `_ranges_for`；Posit／half 可使用 None，INT 缺 range 仍拒絕。BC 缺 range 的 INT 成本清理為 null，非 INT 繼續計算；真實 hook 建立回歸通過。 |

本次重新執行的驗證：

- onnx-mlir venv 與 HTQ venv：各自 `Ran 177 tests — OK`，沒有 skipped；為同一組 177 項，含新增 16 項修正回歸。
- tiny Qwen3 真實 native BC：固定 2 個校準窗口，分別使用原 ranges 與加倍 ranges，在臨時目錄重新建表。兩次皆 SUCCESS；14／14 個投影的 INT8 activation C 項改變，weight B 與非 INT C 保持相同。prefix／原固定 ranges 最大相對差為 0.360881，確認不是只測到原 ranges 恰好相同的情況。沒有使用完整 Qwen3 模型或付費 API。
- 核對修正者保存的 `runs/lm_rule_tiny_review_20261114` 與 `runs/moe_rule_tiny_review_20261114`：兩者均 STOPPED 且有 held-out 報告，validation／test NLL 與舊 tiny runs 相同；新 LM run 記錄 artifact digest，新 MoE manifest 綁定 context。

使用上的連帶影響：舊 MoE manifest 缺少新 context 綁定，且 worker code hash 已改，重新評估前需要建立新 manifest；Qwen3 舊 BC cache 不會沿用。已完成的歷史報告保留為當時版本的紀錄。此次未重跑完整模型閉環或 live Claude pilot，也未改變 MoE 尚未支援的工具、自訂 calibration provenance、evaluator gate 等既有範圍限制。
