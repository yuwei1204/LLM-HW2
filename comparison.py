"""
Part C：傳統 vs 現代方法比較腳本
--------------------------------
執行方式：
    python comparison.py
    python comparison.py --model gemini-2.0-flash  # 指定模型
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

from modern_methods import LLMWorkflow, SUMMARY_MAX_LENGTH
from traditional_methods import (
    SIMILARITY_TEST_TEXTS,
    CLASSIFICATION_TEST_TEXTS,
    StatisticalSummarizer,
    TopicClassifier,
    RuleBasedSentimentClassifier,
    TFIDFSimilarityCalculator,
    SUMMARY_RATIO,
    SUMMARY_MAX_SENTENCES,
    SUMMARIZATION_TEXT,
    plot_similarity_matrix,
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True, parents=True)


@dataclass
class Metric:
    category: str
    label: str
    traditional_value: float | str
    modern_value: float | str


def benchmark_similarity(model: str) -> Tuple[List[Metric], np.ndarray]:
    """執行相似度計算效能測試：比較 TF-IDF 與 AI 方法"""
    print("-> 計算 TF-IDF 相似度 ...", flush=True)
    calculator = TFIDFSimilarityCalculator()
    workflow = LLMWorkflow(model=model)

    start = time.perf_counter()
    manual_matrix = calculator.manual_similarity(SIMILARITY_TEST_TEXTS)
    traditional_time = time.perf_counter() - start

    print("   呼叫 AI 相似度 API ...", flush=True)
    ai_start = time.perf_counter()
    sim = workflow.similarity(SIMILARITY_TEST_TEXTS[0], SIMILARITY_TEST_TEXTS[1])
    ai_time = time.perf_counter() - ai_start

    # Evaluate Accuracy using AI
    tfidf_score = manual_matrix[0][1] * 100
    trad_acc_score = workflow.evaluate_similarity_score(SIMILARITY_TEST_TEXTS[0], SIMILARITY_TEST_TEXTS[1], tfidf_score)
    time.sleep(1)
    modern_acc_score = workflow.evaluate_similarity_score(SIMILARITY_TEST_TEXTS[0], SIMILARITY_TEST_TEXTS[1], sim.raw_score)
    time.sleep(1)

    metrics = [
        Metric("相似度計算", "準確率(由AI評估)", f"{trad_acc_score}%", f"{modern_acc_score}%"),
        Metric("相似度計算", "處理時間(秒)", round(traditional_time, 3), round(ai_time, 3)),
        Metric("相似度計算", "成本(USD)", 0, "~0.02"),
    ]

    plot_similarity_matrix(manual_matrix, "TF-IDF Similarity", RESULTS_DIR / "tfidf_similarity_matrix.png")
    print("   相似度比較完成。", flush=True)
    return metrics, manual_matrix


def benchmark_classification(model: str) -> List[Metric]:
    """執行文本分類效能測試：比較規則式與 AI 方法"""
    print("-> 執行規則式分類 ...", flush=True)
    sentiment_classifier = RuleBasedSentimentClassifier()
    topic_classifier = TopicClassifier()
    records: List[Dict[str, str]] = []

    start = time.perf_counter()
    for text in CLASSIFICATION_TEST_TEXTS:
        sentiment_result = sentiment_classifier.classify(text)
        topic, topic_scores = topic_classifier.classify(text)
        records.append(
            {
                "text": text,
                "traditional_sentiment": sentiment_result.label,
                "traditional_topic": topic,
                "traditional_score": sentiment_result.score,
                "topic_scores": json.dumps(topic_scores, ensure_ascii=False),
            }
        )
    traditional_time = time.perf_counter() - start

    print("   呼叫 AI 分類 API ...", flush=True)
    workflow = LLMWorkflow(model=model)
    ai_start = time.perf_counter()
    ai_outputs = []
    for idx, text in enumerate(CLASSIFICATION_TEST_TEXTS, start=1):
        ai_outputs.append(workflow.classify(text))
        print(f"      AI 分類進度 {idx}/{len(CLASSIFICATION_TEST_TEXTS)}", flush=True)
        time.sleep(1)  # Avoid rate limit
    ai_time = time.perf_counter() - ai_start

    for record, ai_result in zip(records, ai_outputs, strict=True):
        record.update(
            {
                "ai_sentiment": ai_result.sentiment,
                "ai_topic": ai_result.topic,
                "ai_confidence": ai_result.confidence,
                "ai_reasoning": ai_result.reasoning,
            }
        )

    df = pd.DataFrame(records)
    df.to_csv(RESULTS_DIR / "classification_results.csv", index=False, encoding="utf-8-sig")

    # 計算準確率 (AI 評估)
    trad_correct_count = 0
    ai_correct_count = 0
    
    for record in records:
        # 評估傳統方法
        if workflow.evaluate_classification(record["text"], record["traditional_sentiment"], record["traditional_topic"]):
            trad_correct_count += 1
        time.sleep(1)  # Avoid rate limit
        # 評估 AI 方法
        if workflow.evaluate_classification(record["text"], record["ai_sentiment"], record["ai_topic"]):
            ai_correct_count += 1
        time.sleep(1)  # Avoid rate limit

    trad_accuracy = f"{round(trad_correct_count / len(records) * 100)}%"
    ai_accuracy = f"{round(ai_correct_count / len(records) * 100)}%"

    print("   文本分類比較完成。", flush=True)
    metrics = [
        Metric("文本分類", "準確率(AI評估)", trad_accuracy, ai_accuracy),
        Metric("文本分類", "處理時間(秒)", round(traditional_time, 3), round(ai_time, 3)),
        Metric("文本分類", "支援類別數", "有限", "無限"),
    ]
    return metrics


def benchmark_summarization(model: str) -> List[Metric]:
    """執行摘要生成效能測試：比較統計式與 AI 方法"""
    print("-> 生成摘要並比較 ...", flush=True)
    summarizer = StatisticalSummarizer()
    start = time.perf_counter()
    traditional_summary = summarizer.summarize(SUMMARIZATION_TEXT, ratio=SUMMARY_RATIO, max_sentences=SUMMARY_MAX_SENTENCES)
    traditional_time = time.perf_counter() - start

    print("   呼叫 AI 摘要 API ...", flush=True)
    workflow = LLMWorkflow(model=model)
    ai_start = time.perf_counter()
    ai_result = workflow.summarize(SUMMARIZATION_TEXT, max_length=SUMMARY_MAX_LENGTH)
    ai_time = time.perf_counter() - ai_start

    comparison_text = [
        "【傳統摘要】",
        *["- " + sentence for sentence in traditional_summary],
        "",
        "【AI 摘要】",
        ai_result.summary,
    ]
    (RESULTS_DIR / "summarization_comparison.txt").write_text("\n".join(comparison_text), encoding="utf-8")

    # 使用 AI 進行評分
    traditional_summary_text = "\n".join(traditional_summary)
    eval_trad = workflow.evaluate_summary(SUMMARIZATION_TEXT, traditional_summary_text)
    eval_ai = workflow.evaluate_summary(SUMMARIZATION_TEXT, ai_result.summary)

    print("   摘要比較完成。", flush=True)
    metrics = [
        Metric("自動摘要", "資訊保留度(由AI評分 1-5)", eval_trad.retention_score, eval_ai.retention_score),
        Metric("自動摘要", "語句通順度(由AI評分 1-5)", eval_trad.fluency_score, eval_ai.fluency_score),
        Metric("自動摘要", "長度控制", "困難", "容易"),
    ]
    return metrics


def write_performance(metrics: List[Metric]) -> None:
    """將效能指標寫入 JSON 檔案"""
    payload = {}
    for metric in metrics:
        if metric.category not in payload:
            payload[metric.category] = {}
        payload[metric.category][metric.label] = {
            "traditional": metric.traditional_value,
            "modern": metric.modern_value
        }
    
    with (RESULTS_DIR / "performance_metrics.json").open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)


def plot_comparison_table(metrics: List[Metric]) -> None:
    """繪製效能比較表格並儲存為 PNG 圖檔"""
    # 設定中文字型 (Windows 預設微軟正黑體)
    matplotlib.rc("font", family="Microsoft JhengHei")
    
    columns = ["評估指標", "傳統方法 (TF-IDF/Rule)", "現代方法 (Gemini)"]
    cell_text = []
    
    current_category = ""
    for m in metrics:
        if m.category != current_category:
            # 加入類別標題行
            cell_text.append([f"【{m.category}】", "", ""])
            current_category = m.category
        cell_text.append([m.label, m.traditional_value, m.modern_value])

    # 動態計算高度
    fig, ax = plt.subplots(figsize=(10, len(cell_text) * 0.8 + 1))
    ax.axis("off")
    
    table = ax.table(
        cellText=cell_text,
        colLabels=columns,
        loc="center",
        cellLoc="center",
        colColours=["#e6e6e6"] * 3
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)  # 調整行高

    # 調整樣式
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            # 表頭
            cell.set_text_props(weight="bold", fontsize=12)
            cell.set_facecolor("#cccccc")
            cell.set_height(0.1)
        else:
            # 內容
            data_row_idx = row - 1
            if cell_text[data_row_idx][1] == "" and cell_text[data_row_idx][2] == "":
                # 這是類別標題行
                cell.set_text_props(weight="bold", color="#2c3e50")
                cell.set_facecolor("#f2f2f2")
                if col == 0:
                    cell.set_text_props(ha="left")
            else:
                # 一般數據行
                cell.set_facecolor("white")

    plt.title("傳統 vs 現代方法效能評估比較", pad=20, fontsize=14, weight="bold")
    output_path = RESULTS_DIR / "comparison_table.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"表格已輸出至: {output_path}")


def run_full(model: str) -> None:
    """執行完整比較流程：相似度、分類、摘要三大任務"""
    print("開始執行完整比較流程，請稍候 ...", flush=True)
    aggregated: List[Metric] = []
    sim_metrics, _ = benchmark_similarity(model=model)
    aggregated.extend(sim_metrics)
    aggregated.extend(benchmark_classification(model=model))
    aggregated.extend(benchmark_summarization(model=model))
    print("-> 寫出比較結果 ...", flush=True)
    write_performance(aggregated)
    plot_comparison_table(aggregated)
    print("比較完成，可至 results/ 取得輸出。")


def main() -> None:
    """程式入口：解析命令列參數並執行比較"""
    parser = argparse.ArgumentParser(description="傳統與現代方法比較")
    parser.add_argument("--model", default=None, help="指定使用的模型")
    args = parser.parse_args()
    run_full(model=args.model)


if __name__ == "__main__":
    main()

