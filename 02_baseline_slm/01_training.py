import os

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

SCRIPT_DIR = os.path.dirname(__file__)
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

MODEL_ID = "Qwen/Qwen3.5-0.8B"
DATA_FILE = os.path.join(REPO_ROOT, "data", "data.txt")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "slm_baseline_checkpoints", "qwen3.5-0.8b-lora")
FINAL_DIR = os.path.join(OUTPUT_DIR, "final")
MAX_LENGTH = 256


def get_torch_dtype():
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


print("Loading chat dataset...")
dataset = load_dataset("text", data_files={"train": DATA_FILE})

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token


def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=MAX_LENGTH)


print("Tokenizing data...")
tokenized_datasets = dataset["train"].map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
)

print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=get_torch_dtype())

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)
model = get_peft_model(model, lora_config)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    warmup_ratio=0.06,
    logging_steps=25,
    save_strategy="epoch",
    save_total_limit=2,
    fp16=torch.cuda.is_available(),
    dataloader_pin_memory=not torch.backends.mps.is_available(),
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets,
    data_collator=data_collator,
)

print("Starting Qwen LoRA fine-tuning...")
last_checkpoint = get_last_checkpoint(OUTPUT_DIR) if os.path.isdir(OUTPUT_DIR) else None
if last_checkpoint is not None:
    print(f"Resuming training from {last_checkpoint}")
trainer.train(resume_from_checkpoint=last_checkpoint)

print("Saving LoRA adapter...")
os.makedirs(FINAL_DIR, exist_ok=True)
trainer.model.save_pretrained(FINAL_DIR)
tokenizer.save_pretrained(FINAL_DIR)
print(f"Baseline LoRA adapter saved to: {FINAL_DIR}")
