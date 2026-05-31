import torch
from tqdm.auto import tqdm
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    Trainer,
    TrainingArguments,
)
from datasets import load_dataset

# 1. Load the Spanish Wikipedia text dataset
print("Loading dataset...")
dataset = load_dataset("davidquicast/wikipedia-txt-spanish", split="train")

# 2. Setup a standard Spanish/multilingual tokenizer
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# 3. Tokenize the corpus
progress_bar = tqdm(total=len(dataset), desc="Tokenizing")


def tokenize_function(examples):
    outputs = tokenizer(examples["text"], truncation=True, max_length=256)
    progress_bar.update(len(examples["text"]))
    return outputs


print("Tokenizing data...")
tokenized_datasets = dataset.map(
    tokenize_function, batched=True, remove_columns=["text"]
)
progress_bar.close()

# 4. Define a compact SLM Architecture
config = GPT2Config(
    vocab_size=tokenizer.vocab_size,
    n_positions=256,
    n_embd=256,  # Higher capacity to absorb vocabulary
    n_layer=6,  # Structured enough for grammatical patterns
    n_head=8,
)
model = GPT2LMHeadModel(config)

# 5. Training Configurations
training_args = TrainingArguments(
    output_dir="./slm_baseline_checkpoints",
    overwrite_output_dir=True,
    num_train_epochs=1,  # Adjust based on your computational time constraints
    per_device_train_batch_size=32,
    save_steps=5000,
    logging_steps=500,
    learning_rate=5e-4,
    weight_decay=0.01,
    fp16=torch.cuda.is_available(),  # Accelerates training if using an NVIDIA GPU
)

# 6. Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets,
)

# 7. Start Training & Save Baseline
print("Starting baseline pre-training...")
trainer.train()

print("Saving baseline model...")
model.save_pretrained("./spanish_baseline_slm")
tokenizer.save_pretrained("./spanish_baseline_slm")
print("Baseline ready!")
