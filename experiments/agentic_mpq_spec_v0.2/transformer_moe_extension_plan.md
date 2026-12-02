# Transformer／MoE 擴充實作交接

日期：2026-11-14。狀態：提供 Claude 實作的規劃稿；本次沒有修改程式、下載模型、執行模型或呼叫 API。下列新增介面與能力均為待實作，不能據此宣稱目前已支援。

## 1. 第一批支援範圍

先使用工作區已存在的模型與研究管線，降低模型準備與數值重現的變因：

| 類別 | 第一批目標 | 執行路徑提案 | 正式品質指標 |
|---|---|---|---|
| Dense Transformer | Qwen3-0.6B | 優先沿用 ONNX-MLIR native 統計／編譯，Torch 作數值對照 | NLL，PPL 作輔助報告 |
| MoE | OLMoE-1B-7B-0924 | 沿用 PyTorch／CUDA 的逐層串流 QDQ；native MoE 另列後續能力 | 自身動態路由下的 NLL／PPL，另附 routing audit |

這是第一批代表模型，不代表任意 Transformer／MoE 都已支援。實作順序為共用介面 → Qwen3 → OLMoE。Agent 控制模型與被量化模型的 ID 必須分開記錄。

## 2. 共用介面先調整

沿用 Runtime、角色、預算、候選池、成本表與證據機制；把目前 CNN 專用的模型／資料／執行假設移到各模型的 Adapter。可新增 `lm_tools.py`、`lm_worker.py`、`moe_tools.py`、`moe_worker.py`，確切檔名由實作安排。

### Context 與資料

- Context 記錄 `model_family`、目標模型 revision、checkpoint／tokenizer hash、執行 backend、dtype、量化器語義版本與合法能力。
- 每個 site 保存 layer、module／projection role、parameter、weight layout、channel axis、量化邊界；MoE 再加 expert index 與 router 關聯。
- ONNX 有 external data 時，hash 必須涵蓋所有權重檔，不能只 hash protobuf。
- 三份資料明確分為 calibration、Agent selection-validation、held-out test。LM manifest 保存文章 ID、token／字元區間、tokenizer、sequence length、tokens hash、有效 next-token 數與 mask 定義。
- 正式資料按文章分組隔離，不能只證明窗口 ID 不同。歷史已用於搜尋／診斷的 test 只能作重現或選擇資料，不能重新宣稱為未看過的 held-out test。

### 品質與成本

- 初版以 NLL 越低越好作選擇依據：`NLL = total_next_token_CE / valid_target_tokens`，`PPL = exp(NLL)`；不可平均各窗口 PPL。
- 保存逐窗口／文章 CE 與 token count，分塊算 loss 後釋放 logits，避免沿用 CNN 的整批 logits 彙整方式。
- BC 梯度的 summed CE 與報告的 mean NLL 分開記錄；輸入／輸出梯度、平方與聚合順序依凍結基準，不無聲改變。
- 成本表與 evidence 綁定模型、量化器、資料、背景配置、loss reduction；MoE 另綁 route mode／route manifest／backward policy。
- 工具先做少量窗口 pilot，量測時間與峰值記憶體，再設定有限預算；不直接沿用 CNN 的時間估計。

### 執行產物與接受條件

目前 Runtime 要求 compile report 後才能 FULL_EVAL／ACCEPT。MoE 第一版沒有已驗證的完整 native 編譯路徑，因此需明確擴充為 **backend-specific execution artifact 驗證**：

| Backend | 執行產物 | 驗收 |
|---|---|---|
| ONNX-MLIR native | 編譯 library、constants、版本與編譯紀錄 | shape／dtype、有限輸出、量化設定與 smoke |
| Torch streamed QDQ | checkpoint／config／quantizer／route policy 的不可變 manifest 與 runtime 驗證報告 | 能載入並執行指定配置、QDQ 與 route 語義一致、有限輸出與 smoke |

實作時要同步修改 Schema、前置檢查與測試；不能讓 Torch 路徑回傳假的 native compile 成功來繞過現有條件。最終報告清楚標示 backend；QDQ 結果不代表低位元 kernel 加速。

## 3. Dense Transformer：Qwen3-0.6B

### 可重用來源

- [qwen3_prepare.py](../mixed_precision/qwen3_prepare.py)：固定 causal mask、token 資料、ONNX export、FP32 對照、`token_nll()`。
- [run_native_bc_pipeline.py](../mixed_precision/run_native_bc_pipeline.py)：`qwen3_spec()`、`native_tables()`。
- [qwen3_swiglu_common.py](../mixed_precision/qwen3_swiglu_common.py)：`node_mapping()`、`load_model()`、`summed_ce()`、`Quantizers`。
- [qwen3_swiglu_grads.py](../mixed_precision/qwen3_swiglu_grads.py)：native／Torch 梯度對照。
- [qwen3_swiglu_criterion.py](../mixed_precision/qwen3_swiglu_criterion.py)：既有 BC 聚合參考。
- [run_native_auto.py](../mixed_precision/run_native_auto.py)：編譯與評估接點。

`qwen3_swiglu_tables.py` 主要輸出研究報告表格，不應僅依檔名當成成本建表工具。

### 第一版範圍與必要修正

1. 沿用28層、每層 q/k/v/o/gate/up/down，共196個投影的選擇單位。Embedding、LM head、norm及activation×activation MatMul的精度另列固定設定與資源範圍。
2. 先支援既有128-token、batch=1、無KV cache的causal-LM執行；其他長度、batch與cache視為後續能力。
3. 權重軸必須明確：Torch Linear 為 `[out,in]`、output axis=0；ONNX MatMul initializer 常為轉置的 `[in,out]`、output axis=1。Activation channel在最後一軸，不能套CNN的NCHW假設。
4. 舊 `qwen3_spec.metrics()` 綁定 `test_tokens.npy`，必須拆出接受明確 split／manifest 的 evaluator，避免 Agent 選擇誤用test。
5. 先重現凍結量化器的 BC `B_weight(w)+C_activation(a)`。舊INT activation是affine；若啟用symmetric／新range，另建量化器版本，重新建表與對齊推論。
6. 候選全集先採已驗證backend支援者；若縮小格式子集做MVP，固定baseline也用相同子集重新搜尋，不能直接比較不同候選全集的歷史knee。
7. 首個閉環先使用 `NONE` 轉換、既有合法rounding。CNN的OS+改寫及AdaRound executor不能直接套到Transformer。後續須新增Linear／MatMul合法改寫、必要bias補償與FP等價驗證；不能跨SiLU、Mul、Norm或Attention任意搬移參數。

### 最小工具

LM context preparation、site／SwiGLU診斷、合法量化候選、native BC建表、搜尋、native編譯、split-aware NLL／PPL、最後一次held-out test。SQNR／其他estimator／OS+逐項通過該模型驗證後才註冊，不能從CNN直接繼承可用狀態。

## 4. MoE：OLMoE-1B-7B

### 可重用來源

- [olmoe_common.py](../mixed_precision/olmoe_common.py)：config、tokenizer、文章窗口、memory-mapped checkpoint與逐層執行。
- [run_olmoe_dynamic_route.py](../mixed_precision/run_olmoe_dynamic_route.py)：`forward(..., routes=None)` 的候選自身動態路由品質與routing audit。
- [run_olmoe_fixed_route.py](../mixed_precision/run_olmoe_fixed_route.py)：固定路由控制、coverage、tiny controls。
- [run_olmoe_proxy_refresh.py](../mixed_precision/run_olmoe_proxy_refresh.py)：`build_table()` 與量化工作狀態下的BC更新。
- [run_olmoe_multipoint.py](../mixed_precision/run_olmoe_multipoint.py)：expert候選、資源成本與既有量化器基礎。
- [run_olmoe_search_final.py](../mixed_precision/run_olmoe_search_final.py)：修正後量化語義入口與資源／配置檢查。

### 必須先對齊的語義

1. **明確使用 `dev_quant(..., corrected=True)`。** 既有入口預設仍為False，舊multipoint表不能直接當新工具成本表。新建表、刷新、推論必須採同一corrected語義；舊結果只作歷史對照。
2. 第一版量化expert的gate／up／down投影。Router、Attention、Norm、Embedding、Head依基準固定設定，並記錄其精度與資源；後續才逐項擴大。
3. 正式validation／test使用 `DYNAMIC_SELF`：候選依自身hidden states重新路由。Router為FP32不等於固定路由。
4. `FIXED_REFERENCE` 保存參考模型選出的expert IDs與routing weights，只用於控制、診斷或明確標記的估計。此checkpoint的top-k權重不重新正規化，須保存原語義。
5. 保存每個expert的routed token數、出現窗口數、routing-weight分布與coverage。零覆蓋不是零敏感度；標UNKNOWN、保護精度或追加資料。歷史基準未觀測expert採BF16權重／FP32 activation，重現時須顯式保留並計入存儲；改採其他政策時另做版本。
6. 搜尋的weight bytes計所有配置權重；BOPs先用凍結校準route counts作proxy，dynamic評估另報實際dispatch。儲存總量不能只算本次被啟動的expert；搜尋範圍與固定部分資源分開記錄。
7. 真正BC refresh須標示近似：forward用目前候選自身dynamic routes；backward若固定當次route、QDQ採identity STE，要保存此policy，不能稱為完整dynamic-router導數。
8. 先沿用逐層串流，避免整個FP32模型常駐GPU。舊研究腳本的歷史路徑、層數／expert數／窗口長度常數，要改由context解析。

### 最小工具

MoE context preparation、expert coverage、合法expert候選、corrected BC建表、搜尋、Torch QDQ runtime驗證、dynamic NLL／PPL與routing audit。再接固定路由診斷與真正BC refresh。

目前未找到可直接重用的MoE SQNR建表介面。先標unavailable，後續另寫有界、分塊的logit-noise工具；不能把固定路由CE或局部MSE改名成SQNR。OS+、AdaRound、HAWQ等只有模型與backend Adapter完成、測試及成本探測通過後才提供。

## 5. 各角色 Prompt 的調整

共用Prompt加入 `model_family`、task、backend、metric、token budget、有效資料／route背景及可用能力。不要把CNN的「convolution」「10-class pool」「residual block」固定套到LM。

| 角色 | Transformer／MoE新增的決策資訊 |
|---|---|
| Coordinator | 以NLL改善與同資源限制比較；分配token／forward／backward與時間預算；MoE正式接受依dynamic品質 |
| Quantization Policy | 理解projection／expert角色、weight layout與axis、合法格式及補償位置；沒有Adapter的變換不可提案執行 |
| Evaluation Policy | 辨識SwiGLU／Attention與MoE coverage／route shift；依明確Context選成本、補測與refresh，不混用fixed／dynamic證據 |
| Search | 使用完整候選與正確資源scope；MoE不得把未觀測expert當零成本；需要補測時保留model／quantizer／route refs |

四／三／單Agent共用相同資訊與工具，權限仍由已驗證能力限制。變體測試需涵蓋模型版本、同模型quantizer切換，以及MoE route context變動。

## 6. Claude 實作順序與驗收

| 順序 | 交付 | 驗收條件 |
|---|---|---|
| T0 | 共用Context、語義metadata、backend-specific execution artifact | CNN既有回歸維持通過；模型／route／資料版本不相容時拒絕；不偽造編譯成功 |
| T1 | Qwen3 context與streaming evaluator | 196個唯一site映射正確；三份文章資料互斥；NLL／PPL／target count正確；外部權重hash完整 |
| T2 | Qwen3工具閉環 | 原量化語義下BC與舊基準一致；rule完成建表→搜尋→編譯→validation→接受；最後再做held-out test |
| M0 | OLMoE context、corrected量化器、streamed runtime | Tiny FP32 dynamic對參考實作一致；相同FP32的fixed-route replay一致；CPU／GPU量化語義對齊 |
| M1 | OLMoE coverage、BC、搜尋與dynamic評估 | 缺coverage／range／配置不可當零；route背景變更使相關成本失效；rule閉環以dynamic品質選最佳解 |
| M2 | MoE診斷與BC refresh | fixed/dynamic分開報告；refresh的forward／backward語義可追溯；證據版本跨Agent可讀 |
| X0 | 變體與live驗證 | 四／三／單Agent同工具／資料／預算；先離線回歸，再有明確費用上限的live小規模整合 |
| X1 | 方法擴充 | Linear／expert OS+、AdaRound、SQNR／HAWQ等逐項有Adapter、數值對照與能力登錄；不要求第一版一次完成全部 |

先做小型隨機模型與少量窗口smoke，再做真實模型的基準重現。Tiny／mock只驗證工程正確性，不能作模型品質證據。正式多Agent比較需在上述數值及語義控制通過後進行。
