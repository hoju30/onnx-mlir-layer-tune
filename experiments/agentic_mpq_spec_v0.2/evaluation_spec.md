# H3 評估規格

[文件索引](README.md) · [研究與消融](research_plan.md)

版本：`eval.2` · 日期：2026-11-28 · 狀態：§5.4 判定標準已由使用者確認（2026-11-28）；執行前要先完成 §7 的實作。eval.2 依 LM 新的量化器選項改寫 §2.3 的非 LLM 自適應搜尋（網格維持 8 格），見文末版本紀錄。

本規格定義學位論文中 H3 的實驗（[research_plan.md](research_plan.md) §18.4）：不逐模型人工調整時，Agent 依同一次 Run 內的回饋接手規則式流程留給人的決定，品質是否接近人工調整的規則、成本是否可控、重跑之間是否穩定。之後的評估 Run 一律照本規格執行，論文的實驗章節也以本規格為準。

---

## 1. 開發集與評估集

| 用途 | 模型與資源點 | 說明 |
|---|---|---|
| 開發集 | ResNet18 knee、Qwen3-0.6B knee | Prompt 0.13–0.36 都是根據這兩個設定上的 Run 修改的（0.36 的 LM 量化器方法只用工具層級的檢查驗證，沒有 live run）。結果只能當開發紀錄報告，不能當 H3 的證據 |
| **評估集（主要）** | **ResNet18 aggressive、Qwen3-0.6B aggressive** | 開發期間沒有 Agent Run。ResNet18 aggressive 只跑過規則式 A／B（A6 消融），不影響 Prompt |
| 評估集（擴充，選做） | EfficientNet-B0 或 MobileNetV2 的 knee／aggressive | 先前實驗顯示最佳設定隨模型改變（例如 posit 權重在 EfficientNet 上有幫助、在 ResNet18 上沒有）。這是 Agent 優勢最可能出現的地方，但要先建 agentic context |

資源點的上限取自各 context 的 `resource_points`：

| 模型 | 資源點 | R | max BOPs | max weight bytes |
|---|---|---|---|---|
| ResNet18 | aggressive | 0.579 | 6.72e10 | 6.76 MB |
| Qwen3-0.6B | aggressive | 0.560 | 2.02e12 | 246.7 MB |

不在範圍內：
- OLMoE：MoE 工具不完整（沒有 GPU 工具），而且 MILP 很慢。
- loose 資源點：上限寬鬆，各方法的差距預期很小。

## 2. 比較對象

四個比較對象使用同一個 context（模型、資料分割、calibration、資源上限）。前三個不用 LLM。

### 2.1 預設規則（H3 的主要對照）

事前定好、所有模型共用，也就是 `RulePolicy` 目前的預設值：
- 權重：context 預設格式 int4／6／8，四捨五入（NEAREST）。
- activation：
  - CNN 固定 int8（A8）；
  - LM 用 context 預設的 int8／p8e1／f16。
- 估計器與 calibration：
  - CNN 用 BC 與 SQNR 各一張表，各做 MILP；
  - LM 只用 BC；
  - 兩者都用 10 個 calibration 樣本。
- 選擇：MILP 在資源上限下求解，驗證至少 2 個候選（`--rule-min-candidates 2`），依 validation 取最好的。
- 指令：`cnn-run --policy rule --point aggressive`、`lm-run --policy rule --point aggressive`，其餘參數用預設值。

### 2.2 人工調整規則（上限參考）

人看過實驗結果後逐模型調整的規則。為了可重現，定義為**事先宣告的規則網格中，validation 最好的那一格**，test 只在選定後評估一次。網格是人調整時會考慮的設定：

| 家族 | 權重格式 | activation | rounding | 格數 |
|---|---|---|---|---|
| LM（Qwen3） | {int4／6／8, int4–int8} | {int8／p8e1／f16, INT int4–int8} | {NEAREST, ADAROUND} | 8 |
| CNN（ResNet18） | {int4／6／8, int4–int8} | {A8, A6＋A8} | {NEAREST, ADAROUND} | 8 |

- 預設規則就是網格中的一格，不用另外跑。
- 網格只放格式與 rounding，也就是人工調整時最常調的兩項。activation 的 range 方法與對稱、權重粒度、分組覆寫不放進網格（全部組合會使格數爆增），由非 LLM 自適應搜尋（§2.3）與 Agent 使用。因此 Agent 的 G 可能超過 100%（例如某種 range 方法有幫助時），照實報告。
- 網格內容參考了開發集的經驗，例如 posit 權重在 Qwen3 knee 沒有增益，所以不放進網格。這是人調整時本來就會用的知識，不屬於 Agent 看得到的資訊。
- **調整成本** = 網格所有格的實驗次數、工具時間與實際時間總和，和 Agent 的成本並列報告。
- 選格只看 validation。如果最好的兩格在 validation 上的配對差落在雜訊內（< 2 SE），兩格都要記錄，並以 validation 較好的那格為準。

### 2.3 非 LLM 自適應搜尋

同樣的工具、同樣的工具預算，但用事先宣告的固定程序選擇。用來檢驗 Agent 的表現是否需要 LLM 推理。程序涵蓋 Agent 能選的主要設定：

1. **格式**：用 §2.2 網格各格格式的聯集。
   - LM：權重 int4–int8；activation int4–int8＋p8e1＋f16。
   - CNN：權重 int4–int8；activation A6＋A8。
   - 格式較多的池，預覽值只會更低（MILP 的選項變多），所以不在格式之間預覽；聯集裡各層用哪個格式交給 MILP。
2. **量化器**：依下表順序逐一建池並預覽。預覽值是 PREVIEW_POOL 的 SQNR 成本表加上一次 MILP 的預測損害；SQNR 是端到端量測，能比較不同的 rounding 與 range。便宜的先做，AdaRound 放最後；工具時間不夠就跳過剩下的。

   | 順序 | rounding | activation | 權重粒度 |
   |---|---|---|---|
   | 1 | NEAREST | AFFINE＋BASELINE_FIXED | PER_CHANNEL |
   | 2 | NEAREST | SYMMETRIC＋MSE | PER_CHANNEL |
   | 3 | NEAREST | AFFINE＋PERCENTILE 99.99 | PER_CHANNEL |
   | 4 | NEAREST | AFFINE＋KL | PER_CHANNEL |
   | 5 | ADAROUND | AFFINE＋BASELINE_FIXED | PER_CHANNEL |

3. **選擇**：選預覽值最低的池，照預設規則的估計器建表（LM：BC；CNN：BC 與 SQNR），跑 MILP，驗證 2 個候選，取 validation 最好的。

說明：
- 不放進清單的選項與理由（依構造判斷，不是依開發集的結果）。Agent 仍然可以使用這些選項：
  - STOCHASTIC：不偏，但期望平方誤差比四捨五入大；
  - PER_TENSOR 權重：每個 channel 的 scale 不會比 per-channel 細；
  - 分組覆寫（`overrides`、`rounding_scope`）：要逐模型判斷哪些層，這正是 Agent 的工作；
  - OS+：模型轉換，要選目標層。
- 預覽的樣本數：LM 用 2 個 window（`--rule-preview-samples 2`；聯集每個 projection 35 個候選，每次預覽約 5 分鐘）；CNN 用 10 張圖。BC 一律用 10 個 calibration 樣本，和預設規則相同。
- 用 SINGLE_AGENT 執行。規則沒有角色分工；FOUR_AGENT 子任務的 8 步上限會讓清單做不完（`runs/cnn_rule_preview_20261124` 只預覽到 6 種裡的前 4 種）。預算和 Agent 相同（§3）。
- 指令：

```bash
PREVIEW='[{"rounding": "NEAREST"},
          {"rounding": "NEAREST", "activation": {"symmetry": "SYMMETRIC", "range_method": "MSE"}},
          {"rounding": "NEAREST", "activation": {"range_method": "PERCENTILE", "percentile": 99.99}},
          {"rounding": "NEAREST", "activation": {"range_method": "KL"}},
          {"rounding": "ADAROUND"}]'
lm-run --policy rule --point aggressive --variant SINGLE_AGENT \
  --rule-weight-formats int4,int5,int6,int7,int8 --rule-activation-formats int4,int5,int6,int7,int8,p8e1,f16 \
  --rule-preview-samples 2 --rule-preview-quantizers "$PREVIEW"
cnn-run --policy rule --point aggressive --variant SINGLE_AGENT \
  --rule-weight-formats int4,int5,int6,int7,int8 --rule-activation-formats int6,int8 \
  --rule-preview-quantizers "$PREVIEW"
```

### 2.4 Agent

- 架構：FOUR_AGENT，COMPACT context，BOUNDED history。
- LLM：`qwen/qwen3.7-flash`（OpenRouter，Provider 固定 Alibaba，不允許 fallback）。開發期間都用這個模型。
- Prompt：凍結的版本 `agentic-mpq-roles/0.39`（2026-11-29：posit 機制說明與 activation 大小診斷〔0.37〕、run_facts 的格式家族〔0.38〕、預覽審查 PREVIEW_REVIEW〔0.39〕；0.36 是 2026-11-28 LM 接上完整量化器方法與 PREVIEW_POOL 後的凍結版）。0.37–0.39 的修改都是看了 ResNet18 aggressive 的 Agent 行為後才做的，所以 ResNet18 同時報告 0.36（3 次）、0.37（1 次）、0.38（3 次）與 0.39 的 Agent 結果；0.39 之後不再為 ResNet18 修改。Qwen3 aggressive 沒有任何 Agent run，是 H3 的乾淨評估。
- 每個設定**重跑 3 次**，設定完全相同。
- Agent 只用同一次 Run 內的回饋，沒有跨 Run 的記憶。
- 工具說明只寫定義、機制與成本，不寫在評估模型上實測得到的結論。

## 3. 預算

Agent 與非 LLM 自適應搜尋使用相同的工具預算；預設規則與人工調整規則不受預算限制，只記錄實際花費。

| 項目 | CNN | LM |
|---|---|---|
| 提案步數（全域／子任務） | 60／8 | 60／8 |
| walltime | 7,200 s | 14,400 s |
| tool_calls／backend_calls | 24／8 | 24／8 |
| full_evaluations | 6 | 6 |
| tool_seconds | 5,400 | 10,800 |
| LLM 費用上限 | $0.30 | $0.30 |

LM 的 tool_seconds 用 10,800 秒，ADAROUND 路徑（上限 7,500 秒）才付得起。LM `USE_BC` 用固定扣款（2／4／10 個 window 扣 540／660／1080 秒），不受 context 共用快取影響。

## 4. 公平性與防止洩漏

- Test split 只在每個 Run 結束後，對最終 incumbent 評估一次；任何選擇都不看 test。
- Prompt 凍結後不得修改。若必須修改，就升版，並重跑評估集上**所有** Agent Run。
- 每個 Run 獨立：
  - 沒有跨 Run 的記憶；
  - CNN 的工具快取每個 Run 各自一份；
  - LM 的 BC 統計快取雖然共用，但扣款固定，結果也不顯示快取狀態。
- 四個比較對象使用同一份 context 檔案（hash 記錄在每個 Run 的 manifest）。
- 每個 Run 都用 `setsid` 在獨立程序群組執行，不受 Claude Code session 重啟影響。被外力中斷的 Run 標 `ABORTED.txt` 並重跑，不計入結果。

## 5. 指標與統計

### 5.1 品質

- LM：test NLL，64 個 window、8,128 個 target token。逐 window 配對差用比值估計：diff = Σ(ce_a − ce_b)／Σcount，SE 用 window 層級的 delta method。
- CNN：test top-1（另報 loss），逐張配對差。ResNet18 的 ±1 pp 接近配置之間的雜訊，所以 CNN 的結論要看配對 CI，不能只看點估計。

### 5.2 差距縮小比例 G

G = (Q_預設 − Q_Agent) ／ (Q_預設 − Q_調整)

- Q 以「越低越好」計：LM 用 NLL；CNN 用 −top-1（另報以 loss 計算的 G）。
- G = 100% 表示追上人工調整規則；0% 表示和預設規則相同；負值表示比預設規則差。
- **前提**：預設與調整規則在 test 上的配對差，95% CI 不含 0。否則差距量不出來，那個設定不報 G，只報各方法對預設規則的配對差。
- 非 LLM 自適應搜尋也算 G，作為對照。

### 5.3 穩定度與成本

- 3 次 Agent Run 逐次報 G，再報中位數與最差值。
- 成本：LLM 費用（ledger 的實際費用）、扣的 tool_seconds、實際工具時間、walltime、full evaluation 次數。人工調整規則報網格總成本。

### 5.4 H3 的判定標準（2026-11-28 使用者確認）

**單一評估設定**（ResNet18 aggressive 或 Qwen3 aggressive）符合以下兩項，就算「通過」：
1. 3 次 Agent Run 的 G **中位數 ≥ 50%**；
2. **沒有任何一次** Agent Run 比預設規則顯著差。「顯著差」指對預設規則的 test 配對差，95% CI 全在變差的那一側。

**前提不成立時**：如果某個設定上，預設規則與人工調整規則的 test 配對差 95% CI 含 0，差距量不出來，該設定不算 G：
- 3 次 Agent Run 都沒有顯著比預設規則差，記為「不劣於規則式」；
- 這個結果在整體結論裡另外列出，不算通過，也不算失敗。

**整體結論**：
- 兩個評估設定**都通過**，才說 H3 被支持；
- 只通過一個，寫「部分支持」，並說明是哪一個；
- 兩個都沒通過，寫「不支持」；
- 有設定是「不劣於規則式」時，在結論中照實列出，例如「ResNet18 通過；Qwen3 前提不成立，不劣於規則式」。

另外報告兩項，但不列入判定：
- Agent 的 G 中位數是否高於非 LLM 自適應搜尋的 G，用來判斷 LLM 推理有沒有額外貢獻；
- Agent 的成本相對於人工調整規則的網格成本。

### 5.5 決策與失敗分析

每個 Agent Run 記錄 Agent 實際做的決定：
- 第一個池的格式；
- 試過的量化器設定；
- 估計器與 calibration 數；
- 建了幾個池、驗證了幾個候選；
- 停止的理由。

沒有追上人工調整規則的 Run（G < 50%），依下列類別歸因，可以複選：

| 類別 | 例子（開發集上看過的） |
|---|---|
| 格式遺漏 | 第一個池沒有 int5 權重，之後也沒有補試 |
| 一次綁多個改動 | AdaRound 池同時拿掉 f16 activation |
| 估計器／calibration 選擇 | BC 只用 2 個 window |
| 追 validation 雜訊 | 同一個池反覆搜尋，validation 進步沒有反映到 test |
| 過早停止 | 有可負擔的路徑卻 STOP |
| 協定錯誤 | 無效動作、額度用完 |

## 6. 實驗矩陣與預估

| 設定 | 預設規則 | 人工調整網格（含預設） | 非 LLM 自適應搜尋 | Agent ×3 | 預估總時間 |
|---|---|---|---|---|---|
| ResNet18 aggressive | （網格的一格） | 8 Run，每 Run 約 10–15 分鐘 | 1 Run，約 30 分鐘 | 每 Run 約 15–60 分鐘 | 約 4–5 小時 |
| Qwen3 aggressive | （網格的一格） | 8 Run：NEAREST 約 20 分鐘；ADAROUND 約 70–100 分鐘（AdaRound 每種 ≤6-bit 格式約 25 分鐘） | 1 Run：4 個 NEAREST 池的預覽約 20 分鐘，AdaRound 3 種格式約 75 分鐘，加 BC、編譯與驗證，約 2.5–3 小時（預算上限內） | 每 Run 約 1–3 小時 | 約 15–20 小時 |

- 每個 Run 結束後都做一次 test 評估：Qwen3 約 8 分鐘，ResNet18 預計數分鐘內。
- LLM 費用預估：每個 Agent Run $0.01–0.05，6 個 Run 總計 < $0.5。
- 時間是依開發集的實測粗估，aggressive 點的 MILP 可能比較慢。

## 7. 執行前要完成的實作

| # | 項目 | 影響 Agent 看到的內容？ |
|---|---|---|
| 1 | LM `RulePolicy` 的 CLI 加 `--rule-rounding`（policy 本身已支援，CNN 已有）。**已完成（2026-11-28）**，另加 `--rule-activation`、`--rule-weight-granularity`（CNN 也加）、`--rule-preview-quantizers` | 否 |
| 2 | LM `PREVIEW_POOL`：SQNR 成本表＋一次 MILP，預測損害以「每個 calibration window」為單位，和 CNN 版本相同。Agent 與自適應搜尋都能用（同樣的工具）；LM 的 `--rule-preview-quantizers` 一併開放。**已完成（2026-11-28）**；同時修正 RulePolicy 在 SINGLE_AGENT 預覽完後停住的問題，規則的成本表只算它宣告的估計器（預覽產生的 SQNR 表不算） | **是**：prompt `agentic-mpq-roles/0.36` |
| 2b | LM 完整量化器方法（STOCHASTIC、range 方法與真正對稱、分組覆寫、`rounding_scope`、PER_TENSOR）。**已完成（2026-11-27／28）**，見 IMPLEMENTATION_STATUS | **是**：同上 |
| 2c | 依新的 LM 量化器選項重新決定 §2.2 的 LM 網格與 §2.3 的預覽順序。**已完成（2026-11-28，eval.2）**：網格維持 8 格；非 LLM 搜尋用格式聯集與 5 種量化器的預覽清單，以 SINGLE_AGENT 執行。另加 `RulePolicy(preview_samples=...)` 與 `--rule-preview-samples`（LM、CNN） | 否 |
| 3 | 分析腳本：讀各 Run 的 `test_report.json` 與逐樣本檔，算配對差、G、穩定度、成本，輸出表格 | 否 |
| 4 | 執行腳本：照 §6 的矩陣用 `setsid` 依序執行，每個 Run 完成後做 test 評估並寫狀態檔 | 否 |
| 5 | 測試：上述 1、2 的單元測試；跑完整測試套件 | — |

## 8. 執行順序

1. 完成 §7，Prompt 凍結（0.36，已完成）。§5.4 的判定標準已確認。
2. ResNet18 aggressive：網格 8 Run → 自適應搜尋 → Agent ×3（比較快，可以先驗證整套流程與分析腳本）。
3. Qwen3 aggressive：同上。
4. 分析並寫入 IMPLEMENTATION_STATUS 與論文草稿。結果不論支持或不支持 H3 都如實報告。
5. （選做）建立 EfficientNet-B0 或 MobileNetV2 的 agentic context，用同一份規格擴充評估集。

---

## 版本紀錄

- `eval.1`（2026-11-27）：初稿。
- `eval.2` 補充（2026-11-28）：§5.4 判定標準經使用者確認，並寫明前提不成立時的處理與整體結論。
- `eval.2`（2026-11-28）：LM 接上完整量化器方法（prompt 0.36）後，§2.2 網格維持 8 格（格式×rounding），其他量化器設定說明交給 §2.3 與 Agent；§2.3 改為「格式聯集＋5 種量化器的預覽清單」，以 SINGLE_AGENT 執行；§6 更新 Qwen3 自適應搜尋的時間；§7 第 2c 項完成。
- `eval.2` 補充（2026-11-29）：prompt 升為 0.37（posit 盲點修正），ResNet18 的 Agent 重跑，0.36 的結果保留並一起報告。
- `eval.2` 補充（2026-11-29）：prompt 升為 0.38（run_facts 加入格式家族），ResNet18 的 Agent 再重跑；0.36、0.37 的結果保留。
- `eval.2` 補充（2026-11-29）：prompt 升為 0.39（預覽審查），ResNet18 的 Agent 再重跑；0.36–0.38 的結果保留。0.39 之後凍結。
- `eval.2` 補充（2026-12-01）：0.40（CNN 單一建池入口 `base_pool_id`，由 51kxiz 的「rounding 被迫改回 NEAREST」而來）是 H3 之後的開發版本，**H3 仍以 0.39 為準**：`h3_eval` 的主版本固定為 0.39（`MAIN_PROFILE`，CNN Agent run 一律帶 `--prompt-profile 0.39`），0.40 只能以 `agent_N.prompt040` 的形式另外跑。若要把 0.40 當 H3 的版本，依 §4 要重跑評估集上所有 Agent run，並報告這是看過 ResNet18 行為後的修改。LM 的工具與 prompt 內容在 0.39 與 0.40 相同（只有版本字串不同）。
- `eval.2` 補充（2026-12-02）：0.41（CNN `activation.overrides`：逐組 range method，依賴 0.40 的 `base_pool_id`）同樣是 H3 之後的開發版本，H3 仍以 0.39 為準。若要採用，規則網格與非 LLM 搜尋也要能用逐組 method，才算同樣的工具。
- `eval.2` 補充（2026-12-03）：0.42（CNN Agent）是 H3 之後的開發版本，H3 仍以 0.39 為準。改兩點：
  - 自動預覽的 MILP 配置直接登記成候選，一個新池只花 1 次 backend call。
  - PROPOSE_CANDIDATE 沒給 `base_pool_id` 時，以現任配置的池為基礎。

  規則式 policy 的 run 不套用這兩點（`run_cnn(rule=True)` 會拿掉這兩項設定），所以規則網格與非 LLM 搜尋的池與候選和先前相同。規則的 backend 預算本來就沒用滿，不受第一點影響。
