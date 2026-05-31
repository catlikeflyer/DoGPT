import os
import math

import torch
from tqdm import tqdm
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    GPT2Tokenizer,
    get_linear_schedule_with_warmup,
)
from torch.utils.data import Dataset, DataLoader

# 1. Setup Tokenizer and Model Configuration
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# Tuned for better quality while staying light enough for consumer hardware
config = GPT2Config(
    vocab_size=tokenizer.vocab_size,
    n_positions=256,
    n_embd=128,
    n_layer=4,
    n_head=4,
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
)
model = GPT2LMHeadModel(config)
model.config.pad_token_id = tokenizer.pad_token_id


# 2. Prepare the Dataset
class ChatDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=256):
        with open(file_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        self.examples = []
        for line in lines:
            encodings = tokenizer(
                line,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            self.examples.append(
                {
                    "input_ids": encodings["input_ids"].squeeze(0),
                    "attention_mask": encodings["attention_mask"].squeeze(0),
                }
            )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


data_file = os.path.join("data", "data.txt")
dataset = ChatDataset(data_file, tokenizer)

batch_size = 8
grad_accum_steps = 2
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# 3. Training Loop
device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

epochs = 8
total_steps = math.ceil(len(dataloader) / grad_accum_steps) * epochs
warmup_steps = max(10, int(0.06 * total_steps))
scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

checkpoint_dir = os.path.join("artifacts", "checkpoints")
os.makedirs(checkpoint_dir, exist_ok=True)
best_loss = float("inf")
global_step = 0

print("Starting training loop...")
model.train()
for epoch in range(epochs):
    total_loss = 0
    epoch_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}", unit="batch")
    for batch in epoch_bar:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        optimizer.zero_grad()

        # In causal LM, the labels are the inputs themselves
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        outputs = model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels
        )
        loss = outputs.loss

        loss = loss / grad_accum_steps
        loss.backward()

        if (global_step + 1) % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps
        epoch_bar.set_postfix(loss=f"{(loss.item() * grad_accum_steps):.4f}")
        global_step += 1

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch+1} Complete. Average Loss: {avg_loss:.4f}")

    # Checkpoint each epoch, plus a best-loss checkpoint
    epoch_dir = os.path.join(checkpoint_dir, f"epoch_{epoch + 1}")
    os.makedirs(epoch_dir, exist_ok=True)
    model.save_pretrained(epoch_dir)
    tokenizer.save_pretrained(epoch_dir)
    torch.save(
        {
            "epoch": epoch + 1,
            "global_step": global_step,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "avg_loss": avg_loss,
        },
        os.path.join(epoch_dir, "trainer_state.pt"),
    )

    if avg_loss < best_loss:
        best_loss = avg_loss
        best_dir = os.path.join(checkpoint_dir, "best")
        os.makedirs(best_dir, exist_ok=True)
        model.save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)
        torch.save(
            {
                "epoch": epoch + 1,
                "global_step": global_step,
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "avg_loss": avg_loss,
            },
            os.path.join(best_dir, "trainer_state.pt"),
        )

# 4. Save model and tokenizer
save_dir = os.path.join("artifacts", "dogpt")
os.makedirs(save_dir, exist_ok=True)
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"Model saved to: {save_dir}")
