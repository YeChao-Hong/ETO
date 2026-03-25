# Embedding Model 加载失败问题修复

## 问题描述
```
Failed to initialize embedding model or compute memory embeddings:
data did not match any variant of untagged enum ModelWrapper at line 757496 column 3
```

## 根本原因
Qwen/Qwen3-Embedding-8B 模型的配置文件格式与 transformers 4.37.2 版本不兼容。

## 解决方案

### 方案1: 使用兼容的 Embedding 模型 (已应用 ✓)

将默认 embedding 模型从 `Qwen/Qwen3-Embedding-8B` 改为 `sentence-transformers/all-MiniLM-L6-v2`

**优点:**
- 无需升级依赖
- 模型更小更快 (22MB vs 8GB)
- 兼容性好,稳定可靠
- 对 WebShop 任务足够有效

**修改位置:** `eval_agent/envs/webshop_env.py:59`

### 方案2: 升级 transformers 版本

如果需要使用 Qwen3-Embedding-8B,可以升级 transformers:

```bash
pip install transformers>=4.40.0
```

**注意:** 需要测试是否与其他依赖兼容

### 方案3: 使用其他高质量 Embedding 模型

可选的替代模型:
- `BAAI/bge-small-en-v1.5` - 中文和英文都很好
- `BAAI/bge-base-en-v1.5` - 更大但效果更好
- `intfloat/e5-small-v2` - 轻量级选择

## 使用方法

### 默认使用 (all-MiniLM-L6-v2)
```bash
python eval_agent/main.py --use_memory --use_embedding
```

### 指定其他模型
```bash
python eval_agent/main.py --use_memory --use_embedding \
  --memory_model "BAAI/bge-small-en-v1.5"
```

## 性能对比

| 模型 | 大小 | 速度 | 质量 | 兼容性 |
|------|------|------|------|--------|
| all-MiniLM-L6-v2 | 22MB | 快 | 良好 | ✓ |
| bge-small-en-v1.5 | 133MB | 中等 | 很好 | ✓ |
| Qwen3-Embedding-8B | 8GB | 慢 | 优秀 | ✗ (需要新版本) |

## 验证修复

运行测试确认 embedding 加载成功:
```bash
python eval_agent/main.py --task webshop --use_memory --use_embedding --num_tasks 1
```

应该看到:
```
Loading embedding model sentence-transformers/all-MiniLM-L6-v2 for memory matching...
Computed memory embeddings: torch.Size([1016, 384])
```

而不是:
```
Failed to initialize embedding model or compute memory embeddings: ...
```
