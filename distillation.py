"""
Model Distillation Script: Qwen3 7B Model -> Qwen3 4B INT4
This script performs knowledge distillation from a Qwen3 7B teacher model 
to a smaller Qwen3 4B student model using the Spider txt2sql dataset.

Process:
1. Fine-tune the teacher model on Spider dataset
2. Generate SQL queries from the teacher model
3. Train the student model on teacher-generated queries (distillation)
"""

import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments

# Device setup
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load Spider dataset (questions and queries)
spider_dataset = load_dataset("xlangai/spider")

# Load schema dataset
schema_dataset = load_dataset("richardr1126/spider-schema")

# Create a dictionary of db_id to schema
schema_dict = {example['db_id']: example['Schema (values (type))'] for example in schema_dataset['train']}

def format_prompt(example, schema_dict):
    schema = schema_dict[example['db_id']]
    prompt = f"""You are a database expert. Generate the correct SQL query for the following question using the provided database schema. Use SQLite syntax.

Database Schema:
{schema}

Question:
{example['question']}

SQL:"""
    full_text = f"{prompt} {example['query']}"  # For training, append the ground truth query
    return {"text": full_text}

# Format the train dataset for SFT
formatted_train = spider_dataset['train'].map(lambda ex: format_prompt(ex, schema_dict))

# Load teacher model (Qwen3 7B model)
# Available options: "unsloth/Qwen3-7B-Instruct", "unsloth/Qwen3-14B-Instruct", "unsloth/Qwen3-32B-Instruct"
# Adjust based on available models and VRAM constraints
teacher_model_name = "unsloth/Qwen3-7B-Instruct"  # 7B teacher model
print(f"Loading teacher model: {teacher_model_name}")
teacher, teacher_tokenizer = FastLanguageModel.from_pretrained(
    model_name=teacher_model_name,
    max_seq_length=8192,  # Adjust based on context needs (Spider schemas can be long)
    load_in_4bit=True,    # Quantize to save memory
    dtype=None            # Auto-detect (bfloat16 if supported)
)

# Enable LoRA for efficient fine-tuning
teacher = FastLanguageModel.get_peft_model(
    teacher,
    r=16,  # LoRA rank
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42
)

# Training arguments for teacher
teacher_training_args = TrainingArguments(
    per_device_train_batch_size=2,  # Adjust based on VRAM
    gradient_accumulation_steps=4,
    warmup_steps=5,
    max_steps=100,  # Or num_train_epochs=1 for full pass (~7000 examples)
    learning_rate=2e-4,
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    logging_steps=1,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="linear",
    seed=42,
    output_dir="teacher_outputs"
)

# Set up SFTTrainer for teacher
teacher_trainer = SFTTrainer(
    model=teacher,
    tokenizer=teacher_tokenizer,
    train_dataset=formatted_train,
    dataset_text_field="text",
    max_seq_length=8192,
    args=teacher_training_args
)

# Fine-tune the teacher
print("Fine-tuning teacher model...")
teacher_trainer.train()

# Save the fine-tuned teacher (LoRA adapter)
teacher.save_pretrained("fine_tuned_teacher")
teacher_tokenizer.save_pretrained("fine_tuned_teacher")

# Load fine-tuned teacher for inference
print("Loading fine-tuned teacher for inference...")
teacher, teacher_tokenizer = FastLanguageModel.from_pretrained(
    "fine_tuned_teacher",
    max_seq_length=8192,
    load_in_4bit=True
)
FastLanguageModel.for_inference(teacher)  # Optimize for generation

# Function to generate SQL using teacher model
def generate_sql(example, schema_dict):
    schema = schema_dict[example['db_id']]
    prompt = f"""You are a database expert. Generate the correct SQL query for the following question using the provided database schema. Use SQLite syntax.

Database Schema:
{schema}

Question:
{example['question']}

SQL:"""
    inputs = teacher_tokenizer(prompt, return_tensors="pt").to(device)
    outputs = teacher.generate(**inputs, max_new_tokens=128, temperature=0.7, top_p=0.9)  # Use sampling for variety
    generated_sql = teacher_tokenizer.decode(outputs[0], skip_special_tokens=True).split("SQL:")[-1].strip()
    return {"question": example['question'], "db_id": example['db_id'], "generated_query": generated_sql}

# Generate on train set using teacher model (batched for efficiency)
print("Generating SQL queries from teacher model...")
distilled_dataset = spider_dataset['train'].map(lambda ex: generate_sql(ex, schema_dict), batched=False)

# Format for student training
def format_distilled(example, schema_dict):
    schema = schema_dict[example['db_id']]
    prompt = f"""You are a database expert. Generate the correct SQL query for the following question using the provided database schema. Use SQLite syntax.

Database Schema:
{schema}

Question:
{example['question']}

SQL:"""
    full_text = f"{prompt} {example['generated_query']}"
    return {"text": full_text}

formatted_distilled = distilled_dataset.map(lambda ex: format_distilled(ex, schema_dict))

# Load student model in 4-bit (INT4) - Qwen3 4B model
print("Loading student model (Qwen3 4B int4)...")
student, student_tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-4B-Instruct",  # Qwen3 4B student model
    max_seq_length=8192,
    load_in_4bit=True,  # INT4 quantization
    dtype=None
)

# Enable LoRA
student = FastLanguageModel.get_peft_model(
    student,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42
)

# Training arguments for student
student_training_args = TrainingArguments(
    per_device_train_batch_size=4,  # Larger batch for smaller model
    gradient_accumulation_steps=2,
    warmup_steps=5,
    max_steps=100,
    learning_rate=2e-4,
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    logging_steps=1,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="linear",
    seed=42,
    output_dir="student_outputs"
)

# SFTTrainer for student
print("Fine-tuning student model on distilled data...")
student_trainer = SFTTrainer(
    model=student,
    tokenizer=student_tokenizer,
    train_dataset=formatted_distilled,
    dataset_text_field="text",
    max_seq_length=8192,
    args=student_training_args
)

# Fine-tune the student on teacher-generated data
student_trainer.train()

# Save the distilled student model
print("Saving distilled student model...")
student.save_pretrained("distilled_qwen3_4b_int4")
student_tokenizer.save_pretrained("distilled_qwen3_4b_int4")
print("Distillation complete! Model saved to 'distilled_qwen3_4b_int4'")

