# ONNX-MLIR 量化研究

- [Agentic MPQ 實作](agentic_mpq/README.md)：多 Agent 混合精度 PTQ，包含程式、測試、設定及本機實驗產物。
- [Agentic MPQ 規格](agentic_mpq_spec_v0.2/README.md)：研究設計、角色規格、實作狀態與審查報告。
- [mixed_precision](mixed_precision/)：模型準備、量化與敏感度估計、搜尋、native 編譯、基線研究及模型資產，供 Agentic MPQ worker 重用。
- [imagenet100](imagenet100/)：CNN 資料與模型資產。
- [common](common/)：共用實驗設定。

從編譯器根目錄查看 Agentic MPQ 命令：

```bash
cd experiments/agentic_mpq
PYTHONPATH=src ../../venv/bin/python -m agentic_mpq --help
```

Agentic MPQ 的 native worker 預設使用編譯器專案的 `venv`；GPU worker 預設使用同一工作區的 `HTQ/.venv`，也可透過 CLI 的 `--worker-python`／`--gpu-python` 指定。`contexts/` 與 `runs/` 為本機產物，已排除於 Agentic MPQ 的 Git 追蹤範圍。
