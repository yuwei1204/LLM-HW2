"""
Part A：傳統文本處理方法實作
--------------------------------
- TF-IDF 相似度計算（手動與 sklearn）
- 規則式情感/主題分類
- 統計式自動摘要
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import jieba
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from stopwordsiso import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import platform

# 設定中文字型以解決 Matplotlib 顯示問題
if platform.system() == "Windows":
    plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']
else:
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# -----------------------------------------------------------------------------
# 全域設定參數 (Constants)
# -----------------------------------------------------------------------------

# 統計摘要設定
SUMMARY_RATIO = 0.35          # 摘要比例
SUMMARY_MAX_SENTENCES = 4     # 最大句子數

# 情感分析設定
SENTIMENT_THRESHOLD_POSITIVE = 0.2
SENTIMENT_THRESHOLD_NEGATIVE = -0.2

# 相似度測試文本
SIMILARITY_TEST_TEXTS = [
    "人工智慧正在改變世界, 機器學習是其核心技術",
    "深度學習推動了人工智慧的發展, 特別是在圖像識別領域",
    "今天天氣很好, 適合出去運動",
    "機器學習和深度學習都是人工智慧的重要分支",
    "運動有益健康, 每天都應該保持運動習慣",
]

# 分類測試文本
CLASSIFICATION_TEST_TEXTS = [
    "這家餐廳的牛肉麵真的太好吃了，湯頭濃郁、麵條 Q 彈，下次一定再來！",
    "最新的 AI 技術突破讓人驚艷，深度學習模型的表現越來越好。",
    "這部電影劇情空洞，演技糟糕，完全是浪費時間。",
    "每天慢跑 5 公里，配合適當的重訓，體能進步很多。"
]

# 摘要測試文本
SUMMARIZATION_TEXT = """人工智慧（AI）的發展正在深刻改變我們的生活方式。從早上起床時的智慧鬧鐘，到通勤時的路線規劃，再到工作中的各種輔助工具，AI 無處不在。
在醫療領域，AI 協助醫生進行疾病診斷，提高了診斷的準確率和效率。透過分析大量醫療影像與病歷資料，AI 能夠發現人眼容易忽略的細節，為患者提供更好的治療方案。
教育方面，AI 個人化學習系統可以根據每個學生的學習進度與特點，提供客製化的教學內容。這種因材施教的方式，讓學習變得更加高效與有趣。
然而，AI 的快速發展也帶來挑戰。首先是就業問題，許多傳統工作可能被 AI 取代。其次是隱私與安全疑慮，AI 需要大量資料來訓練，如何保護個資成為重要議題。最後是倫理問題，AI 的決策過程缺乏透明度，可能導致偏見或歧視。
面對這些挑戰，我們需要在推動 AI 發展的同時，建立相應的法律法規與倫理準則。唯有如此，才能確保 AI 技術真正造福人類，創造更美好的未來。"""

INTENSIFIERS = {
    "非常": 1.5,
    "超級": 1.5,
    "有點": 0.6,
    "有些": 0.7,
    "極度": 1.8,
}


def tokenize(text: str) -> List[str]:
    """Segment Chinese text while stripping punctuation and blanks."""
    cleaned = re.sub(r"[^\w\u4e00-\u9fff]", " ", text)
    return [token.strip() for token in jieba.cut(cleaned, cut_all=False) if token.strip()]


# TF-IDF 相似度計算器：提供手動與 sklearn 兩種計算流程
class TFIDFSimilarityCalculator:
    """Compute TF-IDF similarity matrices via manual or sklearn pipelines."""

    def __init__(self, tokenizer: Callable[[str], List[str]] = tokenize) -> None:
        self.tokenizer = tokenizer

    def _manual_tfidf(self, documents: Sequence[str]) -> Tuple[List[Dict[str, float]], List[str]]:
        """手動計算 TF-IDF，包含 calculate_tf 和 calculate_idf 功能"""
        tokenized_docs = [self.tokenizer(doc) for doc in documents]
        vocab = sorted({token for doc in tokenized_docs for token in doc})
        
        # 計算文件頻率（為 calculate_idf 準備）
        doc_freq: Dict[str, int] = Counter()
        for tokens in tokenized_docs:
            for term in set(tokens):
                doc_freq[term] += 1

        total_docs = len(tokenized_docs)
        tfidf_docs: List[Dict[str, float]] = []
        for tokens in tokenized_docs:
            counts = Counter(tokens)
            total = sum(counts.values()) or 1
            tfidf_scores: Dict[str, float] = {}
            for word, count in counts.items():
                # calculate_tf(word_dict, total_words): 計算詞頻
                tf = count / total
                
                # calculate_idf(documents, word): 計算逆文件頻率
                idf = math.log((1 + total_docs) / (1 + doc_freq[word])) + 1
                
                tfidf_scores[word] = tf * idf
            tfidf_docs.append(tfidf_scores)

        return tfidf_docs, vocab

    def manual_similarity(self, documents: Sequence[str]) -> np.ndarray:
        tfidf_docs, vocab = self._manual_tfidf(documents)
        matrix = np.zeros((len(documents), len(vocab)))
        word_index = {word: idx for idx, word in enumerate(vocab)}

        for row_idx, scores in enumerate(tfidf_docs):
            for word, value in scores.items():
                matrix[row_idx, word_index[word]] = value

        norm = np.linalg.norm(matrix, axis=1, keepdims=True)
        norm[norm == 0] = 1
        normalized = matrix / norm
        return normalized @ normalized.T

    def sklearn_similarity(self, documents: Sequence[str]) -> np.ndarray:
        vectorizer = TfidfVectorizer(tokenizer=self.tokenizer)
        tfidf_matrix = vectorizer.fit_transform(documents)
        return cosine_similarity(tfidf_matrix)

# 規則式情感分析的結果資料容器
@dataclass
class SentimentResult:
    label: str
    score: float
    positive_hits: List[str]
    negative_hits: List[str]


# 結合否定詞與強調詞的輕量級情感分類器
class RuleBasedSentimentClassifier:
    def __init__(self) -> None:
        self.positive_words = [
            "好",
            "棒",
            "優秀",
            "喜歡",
            "推薦",
            "滿意",
            "開心",
            "值得",
            "精彩",
            "完美",
        ]
        self.negative_words = [
            "差",
            "糟",
            "失望",
            "討厭",
            "不推薦",
            "浪費",
            "無聊",
            "爛",
            "糟糕",
            "差勁",
        ]
        self.negation_words = ["不", "沒", "無", "非", "別"]

    def classify(self, text: str) -> SentimentResult:
        """規則式情感分類流程：
        1. 計算正負詞數量
        2. 處理否定詞（否定詞+正面詞=負面）
        3. 考慮程度副詞的加權
        4. 返回：正面/負面/中性
        """
        tokens = tokenize(text)
        score = 0.0
        positives: List[str] = []
        negatives: List[str] = []
        negation_active = False
        intensity = 1.0

        # 1. 計算正負詞數量 & 2. 處理否定詞 & 3. 考慮程度副詞
        for token in tokens:
            if token in self.negation_words:
                negation_active = True
                intensity = 1.0
                continue

            if token in INTENSIFIERS:
                intensity = INTENSIFIERS[token]
                continue

            if token in self.positive_words:
                delta = 1.0 * intensity
                if negation_active:
                    delta *= -1
                score += delta
                positives.append(token)
                negation_active = False
                intensity = 1.0
            elif token in self.negative_words:
                delta = -1.0 * intensity
                if negation_active:
                    delta *= -1
                score += delta
                negatives.append(token)
                negation_active = False
                intensity = 1.0
            else:
                intensity = 1.0

        # 4. 返回：正面/負面/中性標籤
        label = "中性"
        if score > SENTIMENT_THRESHOLD_POSITIVE:
            label = "正面"
        elif score < SENTIMENT_THRESHOLD_NEGATIVE:
            label = "負面"

        return SentimentResult(label=label, score=score, positive_hits=positives, negative_hits=negatives)


# 以關鍵字計分的主題分類器，用於快速比較
class TopicClassifier:
    """Keyword-based topic classifier for quick rule comparisons."""

    def __init__(self) -> None:
        self.topic_keywords = {
            "科技": ["AI", "人工智慧", "電腦", "軟體", "程式", "演算法"],
            "運動": ["運動", "健身", "跑步", "游泳", "球類", "比賽"],
            "美食": ["吃", "食物", "餐廳", "美味", "料理", "烹飪"],
            "旅遊": ["旅行", "景點", "飯店", "機票", "觀光", "度假"],
        }

    def classify(self, text: str) -> Tuple[str, Dict[str, int]]:
        scores: Dict[str, int] = defaultdict(int)
        for topic, keywords in self.topic_keywords.items():
            for keyword in keywords:
                scores[topic] += text.count(keyword)

        best_topic = max(scores.items(), key=lambda item: item[1])[0] if scores else "未知"
        return best_topic, scores


# 透過詞頻與位置啟發式進行抽取式摘要
class StatisticalSummarizer:
    """Score sentences with simple heuristics to build extractive summaries."""

    def __init__(self) -> None:
        self.stop_words = set(stopwords("zh"))
        self.stop_words.update(["的", "了", "和", "是", "在", "我", "有", "你", "就", "不", "也", "很", "都", "要", "去", "個", "說", "上", "人"])

    def sentence_score(self, sentence: str, word_freq: Dict[str, float], position: int, total_sentences: int) -> float:
        """
        計算句子重要性分數，需考量：
        1. 高頻詞出現次數
        2. 句子位置（首尾句可加權）
        3. 句子長度（過短或過長需扣分）
        4. 是否包含數字或專有名詞
        """
        tokens = tokenize(sentence)
        if not tokens:
            return 0.0

        # 1. 高頻詞出現次數
        freq_score = sum(word_freq.get(token, 0.0) for token in tokens)

        # 2. 句子位置（首尾句可加權）
        position_bonus = 1.1 if position in {0, total_sentences - 1} else 1.0

        # 3. 句子長度（過短或過長需扣分）
        length_penalty = 0.0
        if len(tokens) < 4:
            length_penalty = -0.5
        elif len(tokens) > 40:
            length_penalty = -0.3

        # 4. 是否包含數字或專有名詞
        numeric_bonus = 1.2 if re.search(r"\d", sentence) else 1.0

        return (freq_score / len(tokens)) * position_bonus * numeric_bonus + length_penalty

    def summarize(self, text: str, ratio: float = SUMMARY_RATIO, max_sentences: int | None = SUMMARY_MAX_SENTENCES) -> List[str]:
        """
        生成摘要步驟：
        1. 斷句並處理中文標點
        2. 分詞並計算詞頻
        3. 計算每句的重要性分數
        4. 選出最高分的句子
        5. 依原文順序輸出摘要
        """

        # 1. 斷句並處理中文標點
        sentences = re.split(r"[。！？\n]", text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            return []

        # 2. 分詞並計算詞頻
        words = [token for sentence in sentences for token in tokenize(sentence) if token not in self.stop_words]
        freq = Counter(words)
        max_freq = max(freq.values(), default=1)
        word_freq = {word: value / max_freq for word, value in freq.items()}

        # 3. 計算每句的重要性分數
        scored_sentences = [
            (sentence, self.sentence_score(sentence, word_freq, idx, len(sentences)))
            for idx, sentence in enumerate(sentences)
        ]

        # 4. 選出最高分的句子
        keep_count = max(1, int(len(sentences) * ratio))
        if max_sentences:
            keep_count = min(keep_count, max_sentences)
        top_sentences = sorted(scored_sentences, key=lambda item: item[1], reverse=True)[:keep_count]

        # 5. 依原文順序輸出摘要
        ordered = sorted(top_sentences, key=lambda item: sentences.index(item[0]))
        return [sentence for sentence, _ in ordered]


def plot_similarity_matrix(matrix: np.ndarray, title: str, output_path: Path | None = None) -> None:
    """Render a heatmap for similarity matrices and optionally persist it."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="YlGnBu")
    plt.title(title)
    plt.xlabel("文件")
    plt.ylabel("文件")
    plt.tight_layout()
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)
    plt.close()

def run_demo(output_dir: Path | None = None, save_files: bool = False) -> None:
    """運行傳統方法示範
    
    Args:
        output_dir: 輸出目錄，僅在 save_files=True 時使用
        save_files: 是否保存文件到磁碟，預設為 False（僅打印結果）
    """
    _tfidf_calculator = TFIDFSimilarityCalculator()
    manual_matrix = _tfidf_calculator.manual_similarity(SIMILARITY_TEST_TEXTS)
    sklearn_matrix = _tfidf_calculator.sklearn_similarity(SIMILARITY_TEST_TEXTS)
    
    sentiment_classifier = RuleBasedSentimentClassifier()
    topic_classifier = TopicClassifier()
    summarizer = StatisticalSummarizer()

    sentiment_results = [
        {
            "text": text,
            "result": sentiment_classifier.classify(text).__dict__,
            "topic": topic_classifier.classify(text)[0],
        }
        for text in CLASSIFICATION_TEST_TEXTS
    ]

    summary = summarizer.summarize(SUMMARIZATION_TEXT, ratio=SUMMARY_RATIO, max_sentences=SUMMARY_MAX_SENTENCES)

    print("=== TF-IDF 相似度（手動） ===")
    print(manual_matrix)
    print("\n=== TF-IDF 相似度（sklearn） ===")
    print(sklearn_matrix)
    print("\n=== 規則式分類結果 ===")
    for item in sentiment_results:
        print(item)
    print("\n=== 統計摘要 ===")
    for sentence in summary:
        print("-", sentence)
    
    # 僅在明確要求時才保存文件
    if save_files and output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        plot_similarity_matrix(manual_matrix, "TF-IDF 手動相似度", output_dir / "tfidf_similarity_manual.png")
        plot_similarity_matrix(sklearn_matrix, "TF-IDF sklearn 相似度", output_dir / "tfidf_similarity_sklearn.png")
        with (output_dir / "traditional_demo.json").open("w", encoding="utf-8") as fp:
            json.dump({"sentiment": sentiment_results, "summary": summary}, fp, ensure_ascii=False, indent=2)
        print(f"\n結果已保存至 {output_dir}")


if __name__ == "__main__":
    run_demo()

