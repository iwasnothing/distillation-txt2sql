# Model Distillation: Qwen3 7B → Qwen3 4B INT4 for Text-to-SQL

This project implements knowledge distillation from a Qwen3 7B teacher model to a Qwen3 4B INT4 student model using the Spider text-to-SQL dataset. The distillation process enables the smaller, quantized model to learn SQL generation capabilities from the larger teacher model.

## Overview

The distillation process consists of three main steps:

1. **Teacher Fine-tuning**: Fine-tune the Qwen3 7B model on the Spider dataset using LoRA
2. **Knowledge Distillation**: Generate SQL queries from the fine-tuned teacher model
3. **Student Training**: Train the Qwen3 4B INT4 model on the teacher-generated queries

## Features

- **Efficient Training**: Uses LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning
- **Memory Efficient**: 4-bit quantization (INT4) for both teacher and student models
- **Spider Dataset**: Uses the standard Spider text-to-SQL benchmark dataset
- **Unsloth Integration**: Leverages Unsloth for optimized training and inference

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended, will fallback to CPU if not available)
- At least 16GB VRAM (for 7B teacher model with 4-bit quantization)
- 8GB+ VRAM for student model training

## Installation

### Option 1: Using requirements.txt (Recommended)

```bash
pip install -r requirements.txt
```

### Option 2: Using install.sh

```bash
chmod +x install.sh
./install.sh
```

### Option 3: Manual Installation

```bash
pip install --upgrade --force-reinstall --no-cache-dir unsloth unsloth_zoo
pip install datasets transformers peft trl torch accelerate bitsandbytes
```

## Usage

### Basic Usage

Run the distillation script:

```bash
python distillation.py
```

The script will:
1. Load the Spider dataset and schema information
2. Fine-tune the Qwen3 7B teacher model
3. Generate SQL queries from the teacher model
4. Train the Qwen3 4B INT4 student model on distilled data
5. Save the final model to `distilled_qwen3_4b_int4/`

### Configuration

You can modify the following parameters in `distillation.py`:

#### Teacher Model
```python
teacher_model_name = "unsloth/Qwen3-7B-Instruct"  # Change if needed
```

#### Training Parameters
- `max_seq_length`: Maximum sequence length (default: 8192)
- `per_device_train_batch_size`: Batch size per device
- `max_steps`: Number of training steps (default: 100)
- `learning_rate`: Learning rate (default: 2e-4)

#### LoRA Parameters
- `r`: LoRA rank (default: 16)
- `lora_alpha`: LoRA alpha (default: 16)
- `lora_dropout`: LoRA dropout (default: 0)

## Output Structure

After running the script, you'll find:

```
.
├── teacher_outputs/          # Teacher model training outputs
├── fine_tuned_teacher/       # Fine-tuned teacher model (LoRA adapter)
├── student_outputs/          # Student model training outputs
└── distilled_qwen3_4b_int4/ # Final distilled student model
```

## Model Information

### Teacher Model
- **Model**: Qwen3-7B-Instruct
- **Quantization**: 4-bit (INT4)
- **Fine-tuning**: LoRA with rank 16
- **Max Sequence Length**: 8192

### Student Model
- **Model**: Qwen3-4B-Instruct
- **Quantization**: 4-bit (INT4)
- **Fine-tuning**: LoRA with rank 16
- **Max Sequence Length**: 8192

## Dataset

The script uses:
- **xlangai/spider**: Spider dataset with questions and SQL queries
- **richardr1126/spider-schema**: Database schema information

The Spider dataset is automatically downloaded on first run.

## Memory Requirements

- **Teacher Model (7B, INT4)**: ~4-6GB VRAM
- **Student Model (4B, INT4)**: ~2-3GB VRAM
- **Training**: Additional 2-4GB VRAM for gradients and optimizer states

Total recommended: **16GB+ VRAM** for smooth operation.

## Troubleshooting

### Out of Memory Errors
- Reduce `per_device_train_batch_size`
- Increase `gradient_accumulation_steps`
- Reduce `max_seq_length` if schemas are not too long

### Model Not Found
If the specified model name is not available, check available models in unsloth:
```python
from unsloth import FastLanguageModel
# Try different model names like:
# "unsloth/Qwen3-7B-Instruct"
# "unsloth/Qwen3-14B-Instruct"
```

### Slow Training
- Ensure you're using CUDA (check device output)
- Use `bf16=True` if your GPU supports it
- Consider using a smaller model if speed is critical

## License

This project uses models and datasets with their respective licenses. Please check:
- Qwen3 models: [Qwen License](https://github.com/QwenLM/Qwen)
- Spider dataset: [Spider License](https://yale-lily.github.io/spider)

## References

- [Unsloth Documentation](https://github.com/unslothai/unsloth)
- [Spider Dataset](https://yale-lily.github.io/spider)
- [Qwen Models](https://github.com/QwenLM/Qwen)

## Contributing

Feel free to open issues or submit pull requests for improvements.

