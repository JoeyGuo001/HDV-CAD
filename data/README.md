# 本地 CAD 检索库

| 文件 | 内容 |
| --- | --- |
| `rag_database.jsonl` | 10,000 条 Seek-CAD Text2SSR 检索记录 |
| `rag_embeddings_bge_m3.npy` | 每条描述对应的 1,024 维 BGE-M3 稠密向量，float32、L2 归一化 |
| `index_manifest.json` | 数据库和向量 SHA-256、模型提交版本、维度及行顺序约定 |
| `Knowledge_Cons.txt` | 生成用的功能边界、SSR 说明及正例 |

JSONL 原样保留本地检索库中的 `description`、`code`、`raw_text`、`source_file`、`source_index` 和 `rag_id`。`source_file` 指向原 Text2SSR 分片名称，`source_index` 保留原分片内位置。这里不包含实验测试集或评测结果。

向量按当前数据库逐行重新生成；第 n 行对应 JSONL 第 n 条记录的 `description`。加载时先验证文件 SHA-256、模型版本、行数、维度和归一化，再对需求编码并融合全文分数。全文倒排索引由同一批描述在运行时构建，无需外部数据库服务。

原始旧缓存抽查不能确认与当前语料逐行对应，因此发布目录使用重建索引。索引重建脚本不拆分或抽样数据，仅编码完整的当前检索语料：

```bash
python scripts/build_index.py
```

BGE-M3 固定到 `index_manifest.json` 记录的模型提交版本；其权重由 Hugging Face 缓存管理，不包含在本仓库中。完整缓存与语料一并随源码提供，不需要 Git LFS 才能运行。
