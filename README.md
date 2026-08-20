# campus-qa
campus-qa 校园智能问答系统 这是一个基于 FastAPI 的 RAG(检索增强生成)智能问答系统,面向校园学生,默认服务广州新华学院(www.xhsysu.edu.cn)。整体流水线:抓取官网 → 清洗分块 → 向量化 → 存入 ChromaDB → 语义检索 → DeepSeek 大模型生成回答,并带防编造的拒答兜底。
