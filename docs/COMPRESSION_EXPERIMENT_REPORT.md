### 基于 GPT-2 概率驱动的算术编码文本压缩实验报告

#### 一、环境与依赖配置
- 虚拟环境：`.\\venv\\Scripts\\Activate.ps1`
- GPU 与 CUDA：
  - `nvidia-smi` 正常；`torch.cuda.is_available()` 为 True
  - `torch 2.5.1+cu121`（CUDA 12.1）
  - GPU：NVIDIA GeForce RTX 4060 Ti（8 GB）
- 关键依赖：Transformers、Datasets、PyTorch、NumPy、Decimal
- 主要路径：
  - 训练数据：`data/raw/snli_1.0_train.jsonl`
  - 测试数据：`data/raw/snli_1.0_test.txt`
  - 清洗输出：`data/processed/snli_8_10_tokens_*.{jsonl,txt}`

#### 二、数据清洗与准备
- 训练集清洗（`scripts/22_snli_data_cleaner.py`）：
  - 规则：筛选 8–10 tokens，去重
  - 小规模预热：5k–10k 句
  - 大规模训练：扩展到 100k 句
- 测试集清洗（`scripts/23_snli_test_processor.py`）：
  - 规则：筛选 8–10 tokens，从 SNLI 测试集中抽取 15 句

#### 三、模型微调与 GPU 优化（`scripts/21_fine_tune_model.py`）
- GPU 稳健性：`check_gpu_status()`、打印 GPU 信息、训练前后清理缓存
- 模型与精度：`torch_dtype=torch.float32`，`device_map="auto"`，`model.to("cuda")`
- 显存自适应：
  - ≥8GB：`batch=8, grad_acc=2`
  - <8GB：`batch=4, grad_acc=4`
- 训练参数（大规模）：`epochs=3, warmup=500, logging=100, save_steps=1000`
- 过程：小规模训练验证 GPU 稳定 → 大规模（~100k 句）训练完成（约 71.5 分钟）

#### 四、压缩测试与算法演进（`scripts/24_compression_test.py`）
1) 初版理论压缩：基于 token 概率信息量求和（存在概率索引逻辑错误）
2) 修复与理论改进：
   - 概率提取修复：第 i 个 token 用 `probs[i-1][token_id]`；首 token 使用均匀或启发式先验
   - 精确信息量：`sum(-log2(p_i))`
   - 动态编码开销估计、概率平滑（下限 1e-6）、语境/重复启发式微调
3) 引入真实算术编码：
   - 初版 `src/compression/optimized_arithmetic_coder.py`（浮点，12B 固定开销）
   - JSON 序列化修复：压缩字节用 `hex()` 存储
4) 高精度与混合优化：
   - 采用 `src/compression/ultra_precise_ac.py`：Decimal 60-bit，高精度区间收缩，单块 8B
   - 最终实现 `src/compression/hybrid_arithmetic_coder.py`：
     - Decimal 高精度 + 概率归一化 + 自适应分块（短文本 8B，长文本分摊头部）
     - 与旧版编码器兼容回退

#### 五、关键问题与修复
- PowerShell `&&` 语法 → 使用分行或 `;`
- `SyntaxError`（数字开头模块名导入）→ 改为脚本直跑
- 终端 `UnicodeEncodeError`（emoji）→ 移除 emoji
- `fp16` 梯度缩放错误 → 关闭 `fp16`，改用 float32
- 路径导入问题 → `sys.path.append(src)`
- 概率提取逻辑错误 → 改为 `probs[i-1][token_id]`
- `math` 作用域 → 统一顶层导入
- 字节 JSON 序列化 → `bytes.hex()`

#### 六、最终测试结果（15 条短句）
- 硬件：RTX 4060 Ti（8 GB）
- 模型：GPT-2（SNLI 8–10 tokens 清洗语料，~100k 句，3 epoch）
- 编码器：混合优化算术编码（Decimal 高精度 + 分块 + 概率归一化）
- 整体表现：
  - 总原始大小：572 bytes
  - 总压缩大小：120 bytes
  - 整体压缩率：0.2098（空间节省 79.02%）

可视化：

![Compression Ratio Curve](images/compression_ratio_curve.png)

![Original vs Compressed Sizes](images/size_bars.png)

#### 七、阶段对比与效果汇总

| 阶段 | 方法/改动 | 固定/估计开销 | 说明 | 平均压缩率（越低越好） | 备注 |
|---|---|---|---|---|---|
| 基线理论1 | 初版理论熵估计（概率错误） | N/A | 概率索引错误导致失真 | ~0.4404 | 失真偏高 |
| 基线理论2 | 修正概率 + 精确信息量 | 动态 1–2B | 更贴近真实 | ~0.1707 | 理论估计 |
| 真实AC v1 | 浮点 AC（12B 固定） | 12B/句 | `optimized_arithmetic_coder.py` | ~0.3147 | 开销偏大 |
| 高精度 AC | `ultra_precise_ac.py` | 8–11B | Decimal 高精度、短句优势 | 0.20x | 显著提升 |
| 混合优化 AC | Decimal + 归一化 + 分块 | 8B（短句） | 最终采用 | 0.2098 | 当前最优 |

注：压缩率 = 压缩后字节数 / 原始字节数。

#### 八、代表性样例
- 最佳压缩：
  - 文本：`Tons of people are gathered around the statue.`
  - 46B → 8B（压缩率 0.1739）
- 较差样例（短句+罕见 token）：
  - 文本：`A man is eating pb and j`
  - 24B → 8B（压缩率 0.3333）

#### 九、结论与展望
- 结论：修正概率提取、采用高精度算术编码并加入混合优化，使实际压缩率由 ~31.47% 显著降低至 20.98%，短文本场景效果突出。固定开销从 12B 降至 8B 为关键；Decimal 精度避免短句精度损失同样重要。
- 展望：
  - 更深入的领域微调（提升极值概率的可信度）
  - 更智能的首 token 先验（基于语域/主题）
  - 句间上下文共享与跨句块编码
  - 位级自定义码流替代 double 打包（进一步压缩头部与数据）

#### 十、参考与产物
- 训练脚本：`scripts/21_fine_tune_model.py`
- 清洗脚本：`scripts/22_snli_data_cleaner.py`, `scripts/23_snli_test_processor.py`
- 测试脚本：`scripts/24_compression_test.py`, `scripts/26_quick_test.py`
- 编码器：`src/compression/ultra_precise_ac.py`, `src/compression/hybrid_arithmetic_coder.py`
- 结果 JSON：`experiments/01_baseline/compression_test_results_*.json`


