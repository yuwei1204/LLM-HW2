
# 心得、成果截圖與分析報告
## part A：傳統文本處理方法
### A-1 TF-IDF 文本相似度計算
(見 traditional_methods.py 中的 TFIDFSimilarity 類別實作)
![TF-IDF 相似度計算實作代碼](screenshot/a1_tfidf_implementation.png)

### A-2-1 規則式文本分類
(見 traditional_methods.py 中的 RuleBasedSentimentClassifier 類別實作)
![規則式情感分類器代碼](screenshot/a2_sentiment_classifier_code.png)
![規則式情感分類結果](screenshot/a2_sentiment_classifier_result.png)

### A-2-2 主題分類器
(見 traditional_methods.py 中的 TopicClassifier 類別實作)
![主題分類器實作代碼](screenshot/a2_topic_classifier.png)

### A-3 統計式文本摘要
(見 traditional_methods.py 中的 StatisticalSummarizer 類別實作)
![統計式摘要器代碼](screenshot/a3_summarizer_code.png)
![統計式摘要生成結果](screenshot/a3_summarizer_result.png)

## part B：現代 AI 方法
### B-1 語意相似度計算
(見 modern_methods.py 中的 LLMWorkflow 類別的 similarity 方法實作)
![AI 語意相似度計算實作](screenshot/b1_ai_similarity.png)

### B-2 文本分類
(見 modern_methods.py 中的 LLMWorkflow 類別的 classify 方法實作)
![AI 文本分類實作](screenshot/b2_ai_classification.png)
### B-3 AI自動摘要
(見 modern_methods.py 中的 LLMWorkflow 類別的 summarize 方法實作)
![AI 自動摘要實作](screenshot/b3_ai_summarization.png)

## part C：量化比較
### C-1 結果文件生成
(見 comparison.py 中的比較流程實作)

#### 1. 傳統 vs 現代方法量化比較表
![傳統與現代方式比較](results/comparison_table.png)

**結論**：傳統方法適合對速度要求極高且預算為零的場景；AI 方法在準確度和彈性上具壓倒性優勢，處理時間和小額成本是值得的投資。對於需要高品質結果的應用，AI 方法是明確的選擇。

#### 2. 分類結果分析
從 `results/classification_results.csv` 可以看出傳統與現代方法的差異：

**傳統方法的局限：**
- 情感判斷失準：「太好吃」因詞典沒有「好吃」組合詞而被判為中性
- 主題分類錯誤：「慢跑」因關鍵字列表只有「跑步」而無法匹配，導致誤判為科技
- 依賴固定規則：當所有主題分數為 0 時，會返回字典順序第一個類別

**AI 方法的優勢：**
- 語意理解：能正確識別「好吃」的正面情感和「慢跑」屬於運動
- 高信心度：分類結果信心度達 0.98
- 提供推理：每個判斷都有清晰的理由說明

這展示了從規則式到 AI 方法的核心差異：**從關鍵字匹配升級到語意理解**。

#### 3. 關聯矩陣圖
![tfidf_similarity_matrix](results/tfidf_similarity_matrix.png)

評估的五筆資料為：
```python
CLASSIFICATION_TEST_TEXTS = [
    "人工智慧正在改變世界, 機器學習是其核心技術",
    "深度學習推動了人工智慧的發展, 特別是在圖像識別領域",
    "今天天氣很好, 適合出去運動",
    "機器學習和深度學習都是人工智慧的重要分支",
    "運動有益健康, 每天都應該保持運動習慣",
]
```

從這張圖可以看出：
- 第 1、2、4 筆之間的相關性較高，因為它們都在討論人工智慧與機器學習的主題
- 第 3、5 筆則是關於天氣與運動的內容，因此它們之間分數較高



### C-2 實質性分析

#### 1. 方法特性比較

##### 傳統方法
1. **優勢**：計算效率高、成本為零、可解釋性強。
2. **限制**：需手動調整規則，對語意變化敏感度低，擴充成本高。
3. **適用場景**：文本結構固定、類別數有限、需快速部署且無法使用外部 API 的情境。

##### AI 方法
1. **優勢**：理解語境與跨語言語意，可同時輸出多維度結果，支援即時調整摘要長度。
2. **限制**：存在費用與延遲，回應具隨機性需做版本控管。
3. **適用場景**：語意複雜度高、多語種、多任務輸出、重視自然語言互動的應用。

#### 2. 實作心得

##### 實作中遇到的困難
1. **傳統方法的詞典建構**：中文情感詞典與主題關鍵字需手動整理，容易遺漏組合詞（如「好吃」）與近義詞（如「慢跑」vs「跑步」），導致分類準確度下降。
2. **TF-IDF 正規化問題**：手動實作時需處理零向量的情況，確保 `norm` 不為零才能進行正規化，避免 division by zero 錯誤。
3. **AI 方法的輸出解析**：LLM 有時會返回 markdown code block 包裹的 JSON，需用正則表達式提取；偶爾輸出格式不符預期，需加入 try-except 容錯機制。
4. **API 重試策略**：處理網路逾時與 rate limit 時，實作指數退避（exponential backoff）策略，平衡重試次數與等待時間。

##### 對兩種方法的理解與感受
- **傳統方法**：依賴預先定義的規則與詞典，執行速度快且結果可預測，但面對新領域或語言變化時需手動更新規則，維護成本高。
- **AI 方法**：能理解語境並推理語意，處理未見過的表達方式時表現更好，但需要 API 費用且回應時間較長，對於精準控制輸出格式需額外設計 prompt。
- **兩者互補而非對立**：傳統方法適合作為第一層過濾器，快速處理大量簡單案例；AI 方法則專注於處理複雜、高價值的案例，兩者結合能達到成本與效能的最佳平衡。

##### 未來的學習方向
1. **混合式架構設計**：研究如何用傳統方法做前置過濾，再將不確定的案例送入 LLM，降低整體 token 消耗。
2. **評估指標設計**：建立更全面的評估框架，不只看準確度，還要考量延遲時間、成本效益、可解釋性等多維度指標。
3. **中文 NLP 特殊處理**：深入研究中文分詞、繁簡轉換、成語與網路用語處理等議題，提升中文文本處理的品質。

#### 3. 應用建議

1. **何時選擇傳統方法**：  
   - 資料格式固定、類別數有限  
   - 需要立即上線又缺乏 API 預算  
   - 需保留模型可解釋性供稽核

2. **何時選擇 AI 方法**：  
   - 高語意複雜度的任務（摘要、評論理解）  
   - 需要多語種、多任務輸出的應用  
   - 使用者體驗重視自然語言互動

3. **結合策略**：先以傳統方法完成基礎過濾，再把高價值樣本送入 GPT，以降低 token 成本並保留審核能力。
