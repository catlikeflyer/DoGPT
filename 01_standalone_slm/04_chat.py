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

print("Type a prompt to test your SLM (or type 'quit' to exit):")

while True:
    user_input = input("\nYou: ")
    if user_input.lower() == "quit":
        break

    input_ids = tokenizer.encode(user_input, return_tensors="pt").to(device)

    # Generate text based on your input
    output = model.generate(
        input_ids,
        max_length=50,
        do_sample=True,
        top_k=40,
        top_p=0.9,
        no_repeat_ngram_size=2,
    )

    response = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f"SLM: {response}")
