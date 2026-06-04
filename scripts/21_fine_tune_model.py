 #!/usr/bin/env python3
"""
GPT-2模型微调训练脚本
使用筛选出的9-12 tokens句子进行微调
"""

import os
import json
import torch
from pathlib import Path
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
import time
from datetime import datetime

def check_gpu_status():
    """检查GPU状态和可用性"""
    print("="*80)
    print("GPU Status Check")
    print("="*80)
    
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.is_available()}")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # 测试GPU计算
        try:
            x = torch.randn(100, 100).cuda()
            y = torch.randn(100, 100).cuda()
            z = torch.mm(x, y)
            print(f"GPU computation test: PASSED")
            print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
            del x, y, z
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"GPU computation test: FAILED - {e}")
            return False
        
        return True
    else:
        print("CUDA not available")
        print("PyTorch version:", torch.__version__)
        print("Will use CPU (very slow)")
        return False

def prepare_training_data():
    """准备训练数据（固定使用原始清洗出的训练集）"""
    print("="*80)
    print("Preparing Training Data")
    print("="*80)
    
    # 固定使用 22_snli_data_cleaner.py 生成的 100k 训练集，不在训练端删除句子
    data_file = Path("data/processed/snli_8_10_tokens_100000_sentences.jsonl")
    
    if not data_file.exists():
        print("Error: Training data not found. Please run 22_snli_data_cleaner.py first.")
        return None
    
    print(f"Using training set: {data_file}")
    print("Loading training data...")
    texts = []
    
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            texts.append(data['text'])
    
    print(f"Loaded {len(texts):,} training sentences")
    
    # 显示数据样本
    print("Sample training data:")
    for i, text in enumerate(texts[:5]):
        print(f"  {i+1}. {text}")
    
    return texts

def setup_model_and_tokenizer():
    """设置模型和分词器"""
    print("\n" + "="*80)
    print("Setting up Model and Tokenizer")
    print("="*80)
    
    model_name = "gpt2"
    
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # 设置pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 检查GPU状态
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU available: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"CUDA version: {torch.version.cuda}")
        
        # 清理GPU缓存
        torch.cuda.empty_cache()
    
    print(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,  # 使用float32避免FP16问题
        device_map="auto" if torch.cuda.is_available() else None
    )
    
    # 确保模型在正确的设备上
    if torch.cuda.is_available():
        model = model.to(device)
        print(f"Model moved to GPU: {device}")
        
        # 如果显存不足，使用梯度检查点
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if gpu_memory_gb < 8:  # 小于8GB
            print("Using gradient checkpointing to save memory")
            model.gradient_checkpointing_enable()
        
        # 显示GPU内存使用情况
        print(f"GPU memory after model loading: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    else:
        print("Warning: CUDA not available, using CPU")
    
    return model, tokenizer

def prepare_dataset(texts, tokenizer, max_length=128):
    """准备训练数据集"""
    print(f"\nPreparing dataset with max_length={max_length}...")
    
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt"
        )
    
    # 创建数据集
    dataset = Dataset.from_dict({'text': texts})
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names
    )
    
    print(f"Dataset prepared: {len(tokenized_dataset)} samples")
    return tokenized_dataset

def setup_training_args():
    """设置训练参数"""
    print("\n" + "="*80)
    print("Training Configuration")
    print("="*80)
    
    # 创建输出目录
    output_dir = Path("models/fine_tuned")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 根据GPU内存调整批次大小
    if torch.cuda.is_available():
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if gpu_memory_gb >= 8:  # RTX 4060 Ti 8GB
            batch_size = 8
            gradient_accumulation_steps = 2
        else:
            batch_size = 4
            gradient_accumulation_steps = 4
    else:
        batch_size = 2
        gradient_accumulation_steps = 8
    
    # 训练参数（针对大规模训练优化）
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        num_train_epochs=3,  # 增加到3个epoch用于大规模训练
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_steps=500,  # 增加warmup步数适应大规模数据
        learning_rate=5e-5,
        weight_decay=0.01,
        logging_dir=str(output_dir / "logs"),
        logging_steps=100,  # 适中的日志记录频率
        save_steps=1000,  # 适中的保存频率
        save_total_limit=3,  # 保存3个检查点
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_pin_memory=torch.cuda.is_available(),  # GPU时启用pin_memory
        fp16=False,  # 暂时禁用FP16以避免梯度缩放问题
        dataloader_num_workers=0,  # Windows兼容性
        report_to=None,  # 禁用wandb
        use_cpu=not torch.cuda.is_available(),  # 明确指定是否使用CPU
        dataloader_drop_last=True,  # 避免批次大小不一致
    )
    
    print("Training arguments:")
    print(f"  Output directory: {output_dir}")
    print(f"  Epochs: {training_args.num_train_epochs}")
    print(f"  Batch size: {training_args.per_device_train_batch_size}")
    print(f"  Gradient accumulation steps: {training_args.gradient_accumulation_steps}")
    print(f"  Effective batch size: {batch_size * gradient_accumulation_steps}")
    print(f"  Learning rate: {training_args.learning_rate}")
    print(f"  Warmup steps: {training_args.warmup_steps}")
    print(f"  FP16: {training_args.fp16}")
    print(f"  Pin memory: {training_args.dataloader_pin_memory}")
    
    return training_args

def start_training():
    """开始训练"""
    print("="*80)
    print("Starting GPT-2 Fine-tuning")
    print("="*80)
    
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 首先检查GPU状态
    gpu_available = check_gpu_status()
    if not gpu_available:
        print("\nWarning: GPU not available. Training will be very slow on CPU.")
        response = input("Continue with CPU training? (y/n): ")
        if response.lower() != 'y':
            print("Training cancelled.")
            return None
    
    try:
        # 1. 准备数据
        texts = prepare_training_data()
        if not texts:
            return
        
        # 2. 设置模型和分词器
        model, tokenizer = setup_model_and_tokenizer()
        
        # 3. 准备数据集
        dataset = prepare_dataset(texts, tokenizer)
        
        # 4. 设置训练参数
        training_args = setup_training_args()
        
        # 5. 设置数据整理器
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,  # GPT-2使用因果语言建模
        )
        
        # 6. 创建训练器
        print(f"\n" + "="*80)
        print("Creating Trainer")
        print("="*80)
        
        # 确保模型在正确的设备上
        if torch.cuda.is_available():
            model = model.cuda()
            print("Model moved to GPU for training")
            print(f"GPU memory before training: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            data_collator=data_collator,
        )
        
        # 7. 开始训练
        print(f"\n" + "="*80)
        print("Starting Training")
        print("="*80)
        print(f"Training started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"Expected duration: ~2-3 hours (100,000 sentences, 3 epochs)")
        else:
            print("Warning: Training on CPU - this will be very slow!")
            print("Expected duration: ~8-12 hours (CPU, large dataset)")
        
        print("="*80)
        
        # 训练前清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        trainer.train()
        
        # 训练后显示GPU内存使用
        if torch.cuda.is_available():
            print(f"GPU memory after training: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        
        # 8. 保存模型
        print(f"\n" + "="*80)
        print("Saving Fine-tuned Model")
        print("="*80)
        
        model_save_path = Path("models/fine_tuned/gpt2-snli")
        model_save_path.mkdir(parents=True, exist_ok=True)
        
        # 保存模型和分词器
        model.save_pretrained(str(model_save_path))
        tokenizer.save_pretrained(str(model_save_path))
        
        # 保存训练信息
        training_info = {
            'model_name': 'gpt2-snli',
            'base_model': 'gpt2',
            'training_data': 'SNLI 9-12 tokens sentences',
            'data_size': len(texts),
            'epochs': training_args.num_train_epochs,
            'batch_size': training_args.per_device_train_batch_size,
            'learning_rate': training_args.learning_rate,
            'training_time': time.time() - start_time,
            'timestamp': timestamp,
            'gpu_used': torch.cuda.is_available(),
            'fp16': training_args.fp16
        }
        
        with open(model_save_path / "training_info.json", 'w', encoding='utf-8') as f:
            json.dump(training_info, f, ensure_ascii=False, indent=2)
        
        print(f"Model saved to: {model_save_path}")
        print(f"Training completed in: {(time.time() - start_time)/60:.1f} minutes")
        
        # 9. 测试微调后的模型
        print(f"\n" + "="*80)
        print("Testing Fine-tuned Model")
        print("="*80)
        
        test_sentence = "The church has cracks in the ceiling."
        print(f"Test sentence: '{test_sentence}'")
        
        # 生成测试
        inputs = tokenizer(test_sentence, return_tensors="pt")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 确保输入和模型在同一设备上
        inputs = {k: v.to(device) for k, v in inputs.items()}
        model = model.to(device)
        
        print(f"Testing on device: {device}")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=inputs['input_ids'].shape[1] + 10,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Generated: '{generated_text}'")
        
        print(f"\n" + "="*80)
        print("Training Summary")
        print("="*80)
        print(f"Model fine-tuned successfully!")
        print(f"Model saved to: {model_save_path}")
        print(f"Training time: {(time.time() - start_time)/60:.1f} minutes")
        print(f"Data size: {len(texts):,} sentences")
        print(f"Ready for compression testing!")
        
        return model_save_path
        
    except Exception as e:
        print(f"\nTraining failed: {e}")
        print("Please check the error and try again.")
        return None

if __name__ == "__main__":
    print("Starting GPT-2 Fine-tuning for SNLI Compression")
    print("="*80)
    
    result = start_training()
    
    if result:
        print(f"\nFine-tuning completed successfully!")
        print(f"Model ready for compression testing!")
    else:
        print(f"\nFine-tuning failed. Please check the logs.")
