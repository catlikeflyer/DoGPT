import os

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

save_dir = os.path.join("artifacts", "dogpt")
tokenizer = GPT2Tokenizer.from_pretrained(save_dir)
model = GPT2LMHeadModel.from_pretrained(save_dir)

device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
model.to(device)
model.eval()

seed_phrase = "Hola"
input_ids = tokenizer.encode(seed_phrase, return_tensors="pt").to(device)

output = model.generate(
    input_ids,
    max_length=40,
    no_repeat_ngram_size=2,
    do_sample=True,
    top_k=50,
    top_p=0.92,
)

print("--- Model Generated Response ---")
print(tokenizer.decode(output[0], skip_special_tokens=True))
