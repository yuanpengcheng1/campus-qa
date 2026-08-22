"""
本地重排序器(cross-encoder)。

模型:Alibaba-NLP/gte-reranker-modernbert-base
- 对 (问题, 候选文本) 拼接编码,取分类头 logits 经 sigmoid 得 0-1 相关度;
- modernbert 为无 token_type_ids 架构,直接用 AutoTokenizer 的 pair 输入;
- 模型文件体积较大,采用「懒加载」:首次查询时才加载,启动不阻塞;
- 模型缺失 / 加载失败 / 推理异常 → 自动降级(跳过重排),不中断问答。

模型文件由用户本地下载(本机无法直连 HuggingFace),通过
RERANK_LOCAL_PATH 指定本地目录;未配置时尝试按模型名加载。
"""
from __future__ import annotations

import logging

from .config import Config

logger = logging.getLogger(__name__)

# 每条候选送入模型的文本上限(标题 + 正文前缀),控制推理长度与耗时
MAX_PASSAGE_CHARS = 120
BATCH_SIZE = 8


class LocalReranker:
    """基于本地 cross-encoder 的轻量重排器。"""

    def __init__(
        self,
        model_path: str | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.model_path = model_path or Config.RERANK_LOCAL_PATH or None
        self.enabled = Config.RERANK_ENABLED if enabled is None else enabled
        self._model = None
        self._tok = None
        self._load_error = ""

    # ---------- 状态 ----------
    @property
    def mode(self) -> str:
        """重排模式:local / skipped_no_model / skipped_error / disabled。"""
        if not self.enabled:
            return "disabled"
        if self._model is None:
            if self._load_error:
                return "skipped_error"
            return "skipped_no_model"
        return "local"

    @property
    def available(self) -> bool:
        return self._model is not None

    # ---------- 加载 ----------
    def _ensure_loaded(self) -> bool:
        """懒加载模型;失败仅记录,不抛异常。"""
        if self._model is not None:
            return True
        if not self.enabled:
            return False

        # 仅支持本地路径加载:模型文件由用户下载后经 RERANK_LOCAL_PATH 指定。
        # 未配置时直接跳过(本机通常无法直连 HuggingFace,在线下载会长时间卡住)。
        import os

        path = self.model_path or ""
        if not path or not os.path.isdir(path):
            # 未配置路径属于"跳过"而非"错误",不设置 _load_error
            logger.warning(
                "未配置本地重排模型路径(RERANK_LOCAL_PATH=%r),跳过重排", path
            )
            return False

        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as e:  # pragma: no cover
            self._load_error = f"未安装 transformers/torch: {e}"
            logger.warning("重排器不可用:%s", self._load_error)
            return False
        try:
            logger.info("正在加载本地重排模型 %s ...", path)
            self._tok = AutoTokenizer.from_pretrained(path)
            self._model = AutoModelForSequenceClassification.from_pretrained(path)
            self._model.eval()
            logger.info("重排模型加载完成")
            return True
        except Exception as e:  # noqa: BLE001
            self._load_error = f"{type(e).__name__}: {e}"
            logger.warning("重排模型加载失败,本次跳过重排: %s", self._load_error)
            self._model = None
            self._tok = None
            return False

    # ---------- 打分 ----------
    def _score_batch(self, query: str, passages: list[str]) -> list[float]:
        """对一批候选文本打分,返回 0-1 相关度(同步 CPU 推理)。"""
        import torch

        pairs = [(query, p) for p in passages]
        encoded = self._tok(
            pairs,
            max_length=512,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self._model(**encoded).logits  # (batch, num_labels)
        if logits.shape[-1] == 1:
            scores = torch.sigmoid(logits.squeeze(-1))
        else:
            # 多标签头:取"相关"类别(logits[:, 1])的 sigmoid
            scores = torch.sigmoid(logits[:, 1])
        return scores.cpu().numpy().astype(float).tolist()

    def rerank(
        self,
        query: str,
        candidates: list[dict],
    ) -> tuple[list[dict], str]:
        """
        对候选列表重排。

        candidates: [{"doc_id","title","text", ...}] 按当前顺序;
        返回:(按重排分数降序的候选列表,每项新增 score_rerank; 实际使用的模式)
        - 不可用/失败时原样返回候选(保持原顺序),mode 说明原因。
        """
        if not self._ensure_loaded() or not candidates:
            return list(candidates), self.mode

        try:
            texts = [
                f"{c.get('title', '')}\n{c.get('text', '')}"[:MAX_PASSAGE_CHARS]
                or c.get("text", "")[:MAX_PASSAGE_CHARS]
                for c in candidates
            ]
            scores: list[float] = []
            for i in range(0, len(texts), BATCH_SIZE):
                scores.extend(self._score_batch(query, texts[i : i + BATCH_SIZE]))
        except Exception as e:  # noqa: BLE001
            logger.warning("重排推理失败,本次跳过重排: %s", e)
            return list(candidates), "skipped_error"

        ranked = sorted(
            zip(candidates, scores),
            key=lambda pair: (-pair[1], 0),
        )
        result = []
        for c, s in ranked:
            item = dict(c)
            item["score_rerank"] = round(float(s), 6)
            result.append(item)
        return result, "local"
