# v0.2 拆分、命名與增補記錄

[文件索引](README.md)

目前版本：`v0.2-split.4`（2026-11-27；只改 `research_plan.md`，其他文件仍是 split.3 的內容）。split.1 以 `agentic_mixed_precision_workflow_spec_v0.2.md` 為拆分來源；split.2 加入 OpenRouter＋ReAct；split.3 依使用者「好，那先這樣改」的授權，改為四 Agent MAS。這次更新的是規格、Prompt 與設定範例，沒有建立 Runtime 或宣稱工具已實作。

**來源現況**：本次開始時，Downloads 已沒有原始單檔 v0.2、舊 `_split` 解壓資料夾及外層 ZIP，因此不能重新驗證原始單檔 Hash。`source_manifest.json` 保留先前紀錄的來源 Hash；本次以現有 split.2 包為更新基線，先將 29 個檔案完整備份到 [archive/v0.2-split.2_seven_roles.zip](archive/v0.2-split.2_seven_roles.zip)，並以 [快照清單](archive/v0.2-split.2_snapshot_manifest.json) 驗證每檔 SHA256 與 ZIP CRC。沒有重建使用者已移除的原始檔，也沒有修改 `11_10.pptx`。

## split.1 內容分工（歷史）

- 原 §4–§10 分別移至七份 `agents/*.md`，完整保留角色方法、公式、例子、限制與輸入／輸出；新增導覽、政策摘要、工具映射與角色 Prompt 草案。
- 共用 Schema、Runtime、資料／快取規則集中管理；角色文件透過連結引用。
- 原 §21 YAML 移到 `configs/experiment.example.yaml`；角色政策、Registry 是拆分後的規格範例，未建置 Loader。
- 原 §13.1 Registry 保留為來源示例，獨立 YAML 加註能力尚未實測，避免設定被誤當能力證據。
- 保留原章節編號；章節歸屬、來源行號與來源內容 Hash 見 [source_manifest.json](source_manifest.json)。

## split.1 名稱與語義對照（歷史）

| 原位置／名稱 | 拆分版處理 | 理由 |
|---|---|---|
| §4.4 `TRY_TRANSFORM` | V1 Coordinator 使用 `TRY_OS_PLUS` | 對齊 §25.4 的動作 Enum；Rotation 仍屬未來能力 |
| §2.3 `ESTIMATE_INTERACTION` | `REQUEST_PAIRWISE` | 將原概念性迭代標籤對齊 V1 全域動作；Block／Conditional 等方法仍由 Evaluation 依請求選擇 |
| §2.3 `REFRESH` | `REQUEST_REFRESH` | 對齊正式動作名 |
| §2.3 `RESEARCH` | `RUN_MILP` | 原意為更新 Cost 後重新搜尋，不新增另一個動作 |
| §2.3 `FULL_EVAL` | `REQUEST_FULL_EVAL` | 區分 Global 請求與 Local Evaluation 動作 |
| §25.7 `budget_request` | `requested_budget` | 對齊 §25.4 正式控制輸出 |
| §3.2 `expected_cost` | 保留為早期成本估計，明確標示舊版範例 | 估計、請求與 Budget Grant 不同，不能機械改名 |
| §3.2 `fallback_action` | 新控制輸出用 `on_failure`；遷移須做語義映射 | 不允許未經 Preflight 自動執行失敗分支 |
| §3 `agent`／§25 `agent_role` | 保留 Wrapper 差異，要求 Adapter | 不自行拼成一個未定義的輸入 Schema |
| Local `RETURN`／Global `STOP` | 明確區分局部返回／全域停止 | Local Agent 不可自行終止全域研究流程 |

正式 ActionProposal 以 [共用契約 §25.4](shared/contracts_and_runtime.md) 為準；各角色報告／Quantizer JSON 是 Artifact Payload，並非另一套 LLM 控制輸出。

## split.2：OpenRouter＋ReAct 增補

**來源是使用者本輪授權，並非原始 v0.2 的既有內容。** split.1 的「拆分與命名整理」範圍作歷史保留；目前版本另有以下明確決策與驗收增補：

- 在 `workflow.md` 新增 D-19：第一階段 OpenRouter 作 LLM 入口、ReAct 作控制策略，一個共用模型搭配七角色 Prompt＋Typed Tools，由 Coordinator 全域主控。
- 新增 [shared/openrouter_react.md](shared/openrouter_react.md) 與 [configs/llm_backend.example.yaml](configs/llm_backend.example.yaml)，集中維護 Backend、控制流程與失敗處理。原始 27 章仍保留其歸屬與章號；本輪增補另行標記。
- 原 §20 第 10 點更新：OpenRouter＋ReAct 已定；model_id、SDK／Adapter、Prompt 版本、Timeout／Retry、Token／API Cost 上限仍待選定，GEPA／MASPO 保留後續議題。
- §19／§26 M4 增補設定與 Mock 驗證；M5 增補填妥設定後的最小真實 API Smoke。§18.5 新增 Backend 一致性、實際 Provider、Token／API Cost、失敗／Retry 與完整 Wall-clock 記錄，不允許 silent fallback 混淆消融。

split.2 當時沒有指定具體模型、填入金鑰／價格或任意預算值，沒有建立 Runtime，也沒有呼叫真實 API；當時原始 v0.2 檔案與研究示例數值未修改。這是歷史記錄，不能當成本次原始檔仍存在的證明。

## split.3：四 Agent MAS 與 Search 局部自治

使用者明確保留 MAS 為研究主體，並同意加入獨立 Search Agent。主方案只有四個可呼叫 LLM 的 active roles：

| split.2 七角色 | split.3 主方案 | 決策／工具責任 |
|---|---|---|
| Coordinator | `coordinator` | 全域任務、資源分配提案、接受／回滾／停止 |
| Activation＋Quantizer | `quantization_policy` | 合併 NONE／OS+ 及格式內量化器候選決策；保留原 §6、§7 方法、公式與能力限制 |
| Evaluation | `evaluation`（Evaluation Policy） | 保留自適應量測，並承接 Profiling 的證據解讀、診斷與 Coverage／追加 Calibration 提案 |
| Search | `search` | 候選池、搜尋策略與範圍、已量測交互模型、關鍵補估需求與待驗證配置 |
| Profiling | `modules/profiling.md`、`configs/modules/profiling.yaml` | Graph／Matcher／Calibration Manager／統計工具，不設 Prompt、不呼叫 LLM |
| Compiler | `modules/compiler.md`、`configs/modules/compiler.yaml` | 受控改寫、FP 等價、QDQ、Build／Verify 及失效報告，不呼叫 LLM |

- `agents/` 與 `configs/agent_policies/` 各只保留四份現行角色文件／政策。移除的舊角色設定由完整快照追溯，不讓舊角色被誤載入。原 §5、§10 移入對應模組；原 §6、§7 合併至 `agents/quantization_policy.md`。來源章號保留，現行 Ownership 依本次授權更新，不能再聲稱各章逐字未變。
- D-01／D-10／D-13／D-17／D-19 等決策、流程圖、偽程式、Roadmap、Prompt、Backend／Experiment 索引與研究消融同步更新；D-20 明定分層 MAS 的任務內自治。Coordinator 不必逐工具步驟作 LLM 核准。
- 全域 `RUN_MILP` 遷移為 `RUN_SEARCH`，局部 `SOLVE_MILP` 與工具 `solve_milp` 保留。舊 trace／policy 需顯式 Adapter，先前已提交的工具副作用不得重播。其他全域動作沿用，共 13 個。
- 精確局部動作上界：Quantization Policy 7 個、Evaluation Policy 11 個、Search 9 個；機器設定與角色 Prompt 需逐項一致。跨角色請求仍是正式 ActionProposal，由 Runtime 產生 TaskRequest 狀態產物，不新增第二套 LLM 控制輸出。
- 父 Grant 範圍內可多輪局部決策與排程子任務；超出資源／任務範圍才升級 Coordinator。Budget Manager 仍唯一核准／保留／結算預算，工具版本、失效、等價與合法性不交由模型自由決定。等待補測時暫停任務，避免付費輪詢。
- 明定 `ACCEPT` 為核准已驗證候選升級並可繼續探索，`RETURN` 只結束局部任務；`STOP`／Runtime Hard Stop 才結束 Run。流程圖及偽碼使用獨立控制轉移，避免接受第一個改善後便誤停整個研究迴圈。
- Search 的增量重點是候選池、補測協作與重搜範圍。`MILP_HIGHS` 保留基準；`LP_RELAXATION_REPAIR`、`PARETO_BEAM` 為具體工具擴充提案，先標停用／未驗證，不必全部實作才能啟動。歷史 Registry 的 `HIGHS_MILP` 顯式映射至新名稱。
- LP 分數解必須 rounding／repair 並檢查離散與硬限制；Pareto 需具體擴展／剪枝／多樣性／容量上限。求解界限不等於 Accuracy／PPL 保證；未測與無效資料不補造為 0。
- OpenRouter／ReAct 的模型、驗證、單一 `submit_action`、計費與重試政策沿用，預算由所有 active agents 共用一次，不按角色倍增。沒有新增 API 呼叫或指定任意模型／預算數值。
- 主比較為四 Agent 對三 Agent：三 Agent 只停用獨立 Search 政策，由 Coordinator 承接；保留相同資訊、工具、合法候選全集、資料與總預算，計入全部 Prompt／通訊／重試／等待成本。另可比較 Rule-based／Single-Agent 與固定 Evaluation 政策。

這次沒有編寫可執行 Agent／Solver／Compiler／API Client，也沒有更新簡報。驗證結果與限制記錄在 [validation_report.json](validation_report.json)。

## split.4：H3 改寫（2026-11-27）

- 依使用者的研究定位（學位論文，以系統與方法為主；Agent 用來接手規則式流程中繁瑣的逐模型決定），改寫 `research_plan.md` §18.4 的 H3。
- 原 H3：「Agent 依回饋選 OS+／Quantizer Config／Precision，優於固定策略」。新 H3：不逐模型人工調整時，Agent 依同一次 Run 內的回饋做這些決定，品質接近人工調整的規則，成本可控，重跑之間穩定。
- 新增三個比較對象的定義：預設規則（主要對照）、人工調整規則（上限參考，記錄調整成本）、非 LLM 自適應搜尋。主要指標為差距縮小比例 G，同一設定至少重跑 3 次。
- 前提：經驗只來自同一次 Run；工具說明不寫評估模型上的實測結論；Prompt 凍結於 `agentic-mpq-roles/0.35`，在開發過程沒用過的模型或資源設定上評估。
- 其他文件、角色 Prompt 與設定範例沒有改動。

## 維護原則

1. 總目標、研究約束與 Ownership 改在 `workflow.md`。
2. 四個角色決策與 Prompt 改在對應 `agents/<role>.md`；政策改在 `configs/agent_policies/<role>.yaml`。工具模組契約與設定改在 `modules/`、`configs/modules/`；歷史快照不作現行設定來源。
3. 模型、資料、Precision 候選、Size／BOPs 限制與原有全域預算在實驗 YAML 維護；新增 LLM Token／費用子預算由該實驗引用的共用 Backend 設定提供，解析後納入同一份全域預算，角色不得另設或放寬。
4. Schema、正式 Global Action、Preflight 與狀態規則改在共用 Runtime 文件；角色文件共同引用，避免四份內容漂移。
5. 版本與 Hash 進 Run Manifest；執行狀態存 DB／Artifact Store，不寫回靜態設定。
