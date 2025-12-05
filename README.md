# 113971008_hw2 專案說明

此專案依據《作業2 - 從傳統到現代文本處理方法實作與比較》需求實作，包含三大模組：

1. `traditional_methods.py`：TF-IDF、規則式分類器、統計式摘要
2. `modern_methods.py`：Gemini API 版本的相似度、分類與摘要
3. `comparison.py`：量化比較與成果輸出（image、CSV、TXT、JSON）
4. `report.md`：質性分析報告，包含量化比較表格與心得分析

## 1. 環境建置

```powershell
# 如果 .venv 已存在且遇到權限問題，請先刪除舊的虛擬環境
# Remove-Item -Recurse -Force .venv

# 創建虛擬環境
python -m venv .venv

# 啟動虛擬環境
.venv\Scripts\Activate.ps1

# 安裝套件
pip install -r requirements.txt
```

## 2. 檔案結構

```
113971008_hw2/
├── comparison.py              # Part C：完整比較腳本（生成所有結果文件）
├── modern_methods.py          # Part B：GPT-4o 現代 AI 方法
├── README.md                  # 本文件
├── report.md                  # 分析與心得報告
├── requirements.txt           # Python 套件版本
├── results/                   # 執行 comparison.py 後自動生成
│   ├── tfidf_similarity_matrix.png
│   ├── classification_results.csv
│   ├── summarization_comparison.txt
│   └── performance_metrics.json
├── traditional_methods.py     # Part A：傳統文本處理方法
└── requirment.md              # 作業需求文件
```

## 3. 使用說明

### 3.1 傳統方法

```powershell
python traditional_methods.py --demo
```

- 會顯示 TF-IDF 相似度矩陣
- 會輸出規則分類器的測試結果
- 會針對測試文章產生統計式摘要

### 3.2 現代 AI 方法

```powershell
# .env 或 .nev 皆可放置金鑰（優先讀 .env，再讀 .nev）
$env:GOOGLE_API_KEY="ya29...."   # 預設使用 Gemini

# 執行示範
python modern_methods.py --demo
```

- 自動示範語意相似度、文本分類與摘要
- 內建指數退避重試機制、快取與 API 入口管理
- `.env` 與 `.nev` 皆會自動載入，請設定 `GOOGLE_API_KEY`
- 預設使用 Gemini（gemini-2.5-flash）

### 3.3 量化比較（**生成所有結果文件**）

```powershell
# 使用實際 API（預設使用 Gemini）
    python comparison.py
    python comparison.py --model gemini-2.5-flash  # 指定模型
    python comparison.py --model gemini-2.0-flash  # 指定模型
```

- 會同時呼叫傳統與 AI 方法進行完整比較
- **在 `results/` 目錄自動產生以下 4 個文件：**
  - `tfidf_similarity_matrix.png` - TF-IDF 相似度矩陣熱圖
  - `classification_results.csv` - 傳統與 AI 分類結果對照表
  - `summarization_comparison.txt` - 傳統與 AI 摘要對照
  - `performance_metrics.json` - 效能指標量化數據

> **注意**：`traditional_methods.py --demo` 和 `modern_methods.py --demo` 僅用於測試，結果將印在terminal中，不會生成結果文件。所有最終結果文件都應通過 `comparison.py` 生成。


