import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = os.path.dirname(__file__)

MODEL_ID = "Qwen/Qwen3.5-0.8B"
ADAPTER_DIR = os.path.join(
    SCRIPT_DIR, "slm_baseline_checkpoints", "qwen3.5-0.8b-lora", "final"
)


def get_torch_dtype():
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def test_baseline_model():
    print(f"Loading Qwen base model: {MODEL_ID}")
    print(f"Loading LoRA adapter from: {ADAPTER_DIR}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=get_torch_dtype()
        )
        model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    except Exception as e:
        print(f"Error loading model/adapter: {e}")
        print("Run 02_baseline_slm/01_training.py first to create the adapter.")
        return

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(device)
    model.eval()

    print(f"Model ready on device: {device}\n")
    print("=" * 60)
    print("RUNNING QWEN BASELINE INFERENCE TESTS")
    print("=" * 60)

    test_prompts = ["Hola, que tal?", "Hoy quiero hablar de", "Siento que"]

    for i, prompt in enumerate(test_prompts, 1):
        print(f"\nTest Prompt #{i}: '{prompt}'")
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=60,
                do_sample=True,
                top_k=50,
                top_p=0.92,
                temperature=0.7,
                no_repeat_ngram_size=2,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Generated Output:\n{generated_text}")
        print("-" * 40)


if __name__ == "__main__":
    test_baseline_model()
