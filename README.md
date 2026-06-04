# LMCompress Research Project

## 研究目标

基于概率分布的语言模型微调压缩研究

**核心思路**: 预训练模型 → 提取概率 → 概率编码 → 模型微调 → 评估改进

## 快速开始

### 1. 环境设置

```bash
python -m venv venv
.\venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### 2. 运行实验

```bash
# 步骤1: 提取概率（使用预训练模型）
python scripts/01_extract_probabilities.py

# 步骤2: 分析概率分布
python scripts/02_analyze_probabilities.py

# 步骤3: 测试压缩效果
python scripts/03_test_compression.py

# 步骤4: 微调模型（可选）
python scripts/04_train_model.py

# 步骤5: 评估改进
python scripts/05_evaluate.py
```

## 项目结构

```
LMCompress-Research/
├── src/                    # 源代码
│   ├── models/            # 模型相关（概率提取、微调）
│   ├── compression/       # 压缩算法（编码、解码）
│   ├── training/          # 训练逻辑
│   └── utils/             # 工具函数
├── data/                   # 数据目录
│   ├── raw/               # 原始数据
│   ├── processed/         # 处理后数据
│   └── compressed/        # 压缩数据
├── experiments/            # 实验记录
│   ├── 01_baseline/       # 基线实验
│   ├── 02_probability_analysis/  # 概率分析
│   └── 03_fine_tuning/    # 微调实验
├── models/                 # 保存的模型
├── scripts/               # 执行脚本
├── tests/                 # 测试代码
└── docs/                  # 文档

```

## 核心模块

### 概率提取器

```python
from src.models.probability_extractor import ProbabilityExtractor

extractor = ProbabilityExtractor(model_id="gpt2")
probs_list, targets = extractor.extract("Hello world")
```

### 概率编码器

```python
from src.compression.probability_encoder import ProbabilityEncoder

encoder = ProbabilityEncoder()
stats = encoder.calculate_theoretical_compression(probs_list, targets)
print(f"Compression ratio: {stats['compression_ratio']:.2f}x")
```

## 实验流程

### 阶段1: 基线建立
1. 使用预训练GPT-2
2. 提取概率分布
3. 计算理论压缩率

### 阶段2: 概率分析
1. 分析概率分布特征
2. 识别改进空间
3. 设计优化策略

### 阶段3: 模型微调
1. 在目标数据上微调
2. 对比概率变化
3. 评估压缩率改进

## 配置

编辑 `config.json` 来调整参数：
- `model.pretrained_model`: 预训练模型ID
- `training.use_lora`: 是否使用LoRA微调
- `compression.method`: 压缩方法

## 许可证

MIT License
