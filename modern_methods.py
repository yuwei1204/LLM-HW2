"""
Part B：Gemini AI 現代方法
---------------------------
- 語意相似度計算
- 文本分類（情感 + 主題）
- 自動摘要
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import APITimeoutError, OpenAI as LLMClient, OpenAIError

# 依照使用者需求，固定採用 Gemini（google provider）
DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_TIMEOUT = 30.0
MAX_RETRIES = 3
GOOGLE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# -----------------------------------------------------------------------------
# 全域設定參數 (Constants)
# -----------------------------------------------------------------------------

# 摘要設定
SUMMARY_MAX_LENGTH = 180      # 摘要最大長度


for env_file in (".env", ".nev"):
    if Path(env_file).exists():
        load_dotenv(env_file, override=False)


def resolve_api_key(explicit_key: Optional[str]) -> str:
    """解析 API 金鑰：優先使用明確傳入的參數，否則從環境變數 GOOGLE_API_KEY 讀取"""
    return explicit_key or os.getenv("GOOGLE_API_KEY") or ""


def parse_json_block(content: str) -> Any:
    """從 LLM 輸出中提取 JSON 物件，自動處理 markdown code block 包裹的情況"""
    match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", content, re.IGNORECASE)
    if match:
        content = match.group(1)
    else:
        match = re.search(r"\{[\s\S]*\}", content)
        if match:
            content = match.group(0)
    return json.loads(content)


# 相似度計算結果
@dataclass
class SimilarityResult:
    similarity: float
    raw_score: int
    prompt_tokens: int
    completion_tokens: int


# 文本分類結果（情感+主題）
@dataclass
class ClassificationResult:
    sentiment: str
    topic: str
    confidence: float
    reasoning: str


# 摘要生成結果
@dataclass
class SummarizationResult:
    summary: str
    length_limit: int
    chunked: bool


# 摘要評估結果
@dataclass
class EvaluationResult:
    retention_score: int
    fluency_score: int



# API 進入點：管理 LLM 客戶端（連接 Google Gemini）
class APIEntryPoint:
    def __init__(self, api_key: Optional[str] = None):
        self.client = LLMClient(api_key=resolve_api_key(api_key), base_url=GOOGLE_BASE_URL)

    def call(self, model: str, messages: List[Dict[str, str]], temperature: float = 0.2) -> Dict[str, Any]:
        """呼叫 LLM API 並返回完整的回應字典"""
        return self.client.chat.completions.create(model=model, messages=messages, temperature=temperature).to_dict()


# LLM 工作流程：封裝所有 AI 方法呼叫
class LLMWorkflow:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        cache: Optional[Dict[str, Any]] = None,
    ):
        self.model = model or DEFAULT_MODEL
        self.cache = cache or {}
        self.api_entry = APIEntryPoint(api_key=api_key)

    def _call(self, prompt: str, temperature: float = 0.2) -> Dict[str, Any]:
        """內部方法：呼叫 API 並處理快取與重試邏輯"""
        if prompt in self.cache:
            return self.cache[prompt]

        for attempt in range(MAX_RETRIES):
            try:
                payload = self.api_entry.call(
                    self.model,
                    [
                        {"role": "system", "content": "你是一個專業的 NLP 助理，請一律使用繁體中文回答。"},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temperature,
                )
                self.cache[prompt] = payload
                return payload
            except (APITimeoutError, OpenAIError):
                if attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(2 ** attempt)

    def similarity(self, text1: str, text2: str) -> SimilarityResult:
        """
        1. 設計適當 prompt，考慮主題、語意重疊與觀點一致性。
        2. 回傳 0-100 的相似度分數，可自行正規化為 0-1。
        3. 處理 API 錯誤（逾時、額度、網路）並記錄重試策略。
        """

        # 1. 設計適當 prompt，考慮主題、語意重疊與觀點一致性。
        # 2. 回傳 0-100 的相似度分數，可自行正規化為 0-1。
        prompt = f"""請評估以下兩段文字的語意相似度，綜合考量以下維度：
            1. 主題是否相關（topic relevance）
            2. 語意重疊程度（semantic overlap）
            3. 觀點或立場是否一致（viewpoint alignment）

            文字一：{text1.strip()}
            文字二：{text2.strip()}

            請只輸出 0-100 的整數分數，不需要任何解釋。"""
        
        # 3. 處理 API 錯誤（逾時、額度、網路）並記錄重試策略。
        raw = self._call(prompt)
        score = int(raw["choices"][0]["message"]["content"].strip())
        usage = raw.get("usage", {})
        return SimilarityResult(
            similarity=score / 100,
            raw_score=score,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )

    def classify(self, text: str) -> ClassificationResult:
        """對文本進行情感與主題分類"""
        
        # 1. 設計適當 prompt，明確要求 JSON 格式輸出
        prompt = f"""請針對以下文本完成多維度分類，輸出 JSON：
                        1. sentiment：正面/負面/中性
                        2. topic：科技/運動/美食/旅遊/其他
                        3. confidence：0-1 浮點數
                        4. reasoning：一句話說明
                        文本：{text.strip()}"""
        raw = self._call(prompt)

        # 2. 解析 JSON 輸出
        payload = parse_json_block(raw["choices"][0]["message"]["content"])
        return ClassificationResult(
            sentiment=payload.get("sentiment", "中性"),
            topic=payload.get("topic", "其他"),
            confidence=float(payload.get("confidence", 0.5)),
            reasoning=payload.get("reasoning", ""),
        )

    def summarize(self, text: str, max_length: int = SUMMARY_MAX_LENGTH) -> SummarizationResult:
        """生成文本摘要，支援長文本分段處理"""
        # 處理長文本：分段摘要後整合
        chunks = [text[i : i + 1000] for i in range(0, len(text.strip()), 1000)]
        summaries = []
        for idx, chunk in enumerate(chunks, start=1):
            prompt = f"""請將以下文字摘要為 {max_length} 字以內的繁體中文，並以列點方式呈現重點：
                        [段落 {idx}/{len(chunks)}]
                        {chunk}"""
            summaries.append(self._call(prompt)["choices"][0]["message"]["content"].strip())

        # 整合多段摘要為最終版本
        final_summary = summaries[0] if len(summaries) == 1 else self._call(
            f"""以下是多個段落的摘要，請整合為最終版本，限制 {max_length} 字：
            {" ".join(summaries)}"""
        )["choices"][0]["message"]["content"].strip()

        return SummarizationResult(summary=final_summary, length_limit=max_length, chunked=len(chunks) > 1)

    def evaluate_summary(self, original_text: str, summary_text: str) -> EvaluationResult:
        """評估摘要品質：資訊保留度與語句通順度（1-5 分）"""
        prompt = f"""請針對以下摘要評分（1-5分），輸出 JSON：
                原文：{original_text.strip()}
                摘要：{summary_text.strip()}

                {{
                "retention": <資訊保留度>,
                "fluency": <語句通順度>
                }}"""
        try:
            payload = parse_json_block(self._call(prompt)["choices"][0]["message"]["content"])
            return EvaluationResult(retention_score=int(payload.get("retention", 3)), fluency_score=int(payload.get("fluency", 3)))
        except Exception:
            return EvaluationResult(retention_score=3, fluency_score=3)

    def evaluate_classification(self, text: str, sentiment: str, topic: str) -> bool:
        """評估分類結果是否合理正確"""
        prompt = f"""判斷分類是否合理，輸出 JSON：
                文本：{text.strip()}
                情感：{sentiment} / 主題：{topic}
                {{"correct": true/false}}"""
        try:
            return bool(parse_json_block(self._call(prompt)["choices"][0]["message"]["content"]).get("correct", False))
        except Exception:
            return False

    def evaluate_similarity_score(self, text1: str, text2: str, score: float) -> int:
        """評估給定的相似度分數是否準確（返回準確度評分 0-100）"""
        prompt = f"""評估相似度分數 {score} 是否準確（0-100），輸出 JSON：
                文字一：{text1.strip()}
                文字二：{text2.strip()}
                {{"accuracy_score": <0-100>}}"""
        try:
            return int(parse_json_block(self._call(prompt)["choices"][0]["message"]["content"]).get("accuracy_score", 50))
        except Exception:
            return 50


# 創建全域 workflow 實例
_default_workflow = LLMWorkflow()


def run_demo(model: Optional[str] = None, save_files: bool = False) -> None:
    """運行現代 AI 方法示範
    
    Args:
        model: 使用的模型名稱
        save_files: 是否保存文件到磁碟，預設為 False（僅打印結果）
    """
    workflow = LLMWorkflow(model=model)
    text_a = "人工智慧正在改變世界，機器學習是核心技術之一。"
    text_b = "深度學習是人工智慧的重要分支，推動了許多創新。"

    similarity = workflow.similarity(text_a, text_b)
    classification = workflow.classify("這家餐廳的甜點超級好吃，下次還要再訪。")
    summary = workflow.summarize(
        "AI 的發展正在改變醫療、教育與金融產業，但也帶來隱私與倫理挑戰，需建立相應的法規。",
        max_length=80,
    )

    output = {
        "similarity": asdict(similarity),
        "classification": asdict(classification),
        "summary": asdict(summary),
        "model": model or DEFAULT_MODEL,
        "provider": "google",
    }

    print(json.dumps(output, ensure_ascii=False, indent=2))
    
    # 僅在明確要求時才保存文件
    if save_files:
        Path("results").mkdir(exist_ok=True, parents=True)
        with Path("results/modern_demo.json").open("w", encoding="utf-8") as fp:
            json.dump(output, fp, ensure_ascii=False, indent=2)
        print("\n結果已保存至 results/modern_demo.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemini AI 文本處理示範")
    parser.add_argument("--model", default=None)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    if args.demo:
        run_demo(model=args.model)
        return

    parser.print_help()
    print("\n提示：可使用 `python modern_methods.py --demo` 觀看示範，或於其他模組中匯入並呼叫 ai_* 函式。")


if __name__ == "__main__":
    main()

