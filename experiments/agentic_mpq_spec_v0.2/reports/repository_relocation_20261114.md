# Agentic MPQ 整合至 ONNX-MLIR 專案（2026-11-14）

Agentic MPQ 的程式、規格與本機實驗產物已實際搬入 `onnx-mlir-layer-tune/experiments/`，與其重用的 `mixed_precision` 數值研究程式並列。

| 內容 | 新位置（相對編譯器根目錄） |
|---|---|
| Python 套件、CLI、測試、設定 | `experiments/agentic_mpq/` |
| 模型 context 與數值快取 | `experiments/agentic_mpq/contexts/` |
| 各次實驗、工具產物與報告 | `experiments/agentic_mpq/runs/` |
| 角色規格、研究計畫、實作狀態、審查報告 | `experiments/agentic_mpq_spec_v0.2/` |
| 既有數值程式與模型資產 | `experiments/mixed_precision/`（原位置） |

原工作區 `/home/hoju/test/` 下的 `agentic_mpq` 與 `agentic_mpq_spec_v0.2` 已改為指向新位置的相對 symlink。資料只保留一份；搬移使用同一檔案系統的 rename，沒有複製 24 GB 的模型／執行產物。

這兩個連結支援既有 context、manifest、state、工具 request 與 native library 中保存的絕對路徑。歷史產物與其 hash 不重新改寫。若之後要移除舊連結或搬到另一個工作區，必須另外處理歷史絕對路徑與編譯產物，不能直接刪除相容性連結。

本次必要調整：

- CLI 從套件位置定位專案與編譯器根目錄，使用相鄰規格與 `mixed_precision`；native Python 指向編譯器 `venv`。
- GPU Python 仍指向同一工作區的 `HTQ/.venv/bin/python`；可由 `--worker-python`／`--gpu-python` 覆寫。既有虛擬環境未搬動。
- Transformer 回歸測試的研究程式路徑改為相對新測試位置定位。
- README 的執行命令與 12 個研究程式連結已更新；新增 `experiments/README.md` 作為入口。
- `contexts/` 加入套件 `.gitignore`，與原本已忽略的 `runs/` 一起作為本機產物管理。

搬移前後逐項核對 1,698 個檔案／目錄的類型、inode、大小、mtime 與 symlink 目標：完全一致（程式目錄 1,655 項，規格目錄 43 項）。這項核對在上述必要路徑及文件修改之前完成。

從編譯器根目錄執行：

```bash
cd experiments/agentic_mpq
PYTHONPATH=src ../../venv/bin/python -m agentic_mpq inspect-config
PYTHONPATH=src ../../venv/bin/python -m unittest discover -s tests
```

搬移後驗證結果：

- 從新位置使用 onnx-mlir venv 與 HTQ venv，各自完成相同的 177 項測試：全部通過，沒有 skipped。
- CLI 的 14 個專案、設定、Python、模型與研究資料路徑均存在；baseline 的預設 repo 正確指向編譯器根目錄。
- 6 個既有 context（兩組 ResNet18、Qwen3、tiny Qwen3、OLMoE、tiny OLMoE）全部通過檔案 hash 檢查。
- 舊工作區入口仍能執行 `inspect-config`；未呼叫真實 API。
- 實際由新位置啟動 worker，讀取舊絕對路徑的 tiny Qwen3 native library／constants：1 個 calibration 窗口的 NLL 為 6.262575650069849，與原 compile smoke 差值為 0。
- 實際由新位置啟動 worker，讀取舊絕對路徑的 tiny OLMoE manifest：DYNAMIC_SELF validation NLL 為 6.203385298177014，與原結果差值為 0。
- 歷史 `contexts/`、`runs/` 中的原有檔案沒有修改或遺失；沒有重寫 context、manifest 或 test 報告。60 個入口與計畫文件的本機連結全部有效。
- Git 確認忽略 `contexts/` 與 `runs/`；原本已追蹤的編譯器檔案沒有修改。此次整合內容仍為本機變更，沒有建立 commit。
