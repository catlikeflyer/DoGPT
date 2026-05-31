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

# 1. Choose a prompt that sounds like you
seed_phrase = "Hola"

# 2. Convert text to numbers the model understands
input_ids = tokenizer.encode(seed_phrase, return_tensors="pt").to(device)

# 3. Generate the response
output = model.generate(
    input_ids,
    max_length=40,  # Limits how long the response can be
    no_repeat_ngram_size=2,  # Stops the model from repeating words in a loop
    do_sample=True,  # Enables creative/probabilistic selection
    top_k=50,  # Filters the top 50 most likely next words
    top_p=0.92,  # Restricts to a pool of high-probability words
)

# 4. Convert numbers back into readable text
print("--- Model Generated Response ---")
print(tokenizer.decode(output[0], skip_special_tokens=True))
