# -*- coding: utf-8 -*-
from app.cleaning import clean_text, split_text


def test_clean_text_dedups_lines():
    text = "第一行\n第一行\n   \n  第二行  \n第二行"
    out = clean_text(text)
    assert out.count("第一行") == 1


def test_clean_text_removes_blank():
    assert clean_text("a\u3000b\u00a0c") == "a b c"


def test_split_text_respects_chunk_size():
    chunks = split_text("段一。" * 30, chunk_size=50, chunk_overlap=0)
    assert all(len(c) >= 10 for c in chunks)
    assert len(chunks) >= 2


def test_split_text_filters_too_short():
    assert split_text("短。", chunk_size=50, chunk_overlap=0) == []