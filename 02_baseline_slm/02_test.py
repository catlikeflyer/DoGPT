import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

def test_baseline_model(model_path="./spanish_baseline_slm"):
    print(f"🔄 Loading baseline model from: {model_path}...")
    
    # 1. Load the saved baseline model and tokenizer
    try:
        model = GPT2LMHeadModel.from_pretrained(model_path)
        tokenizer = GPT2TokenizerFast.from_pretrained(model_path)
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("Make sure Phase 1 pre-training completed and saved files to that directory.")
        return

    # Put model in evaluation mode and move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    
    print(f"✅ Model loaded successfully on device: {device}\n")
    print("="*60)
    print("🤖 RUNNING BASELINE WIKIPEDIA-SPANISH INFERENCE TESTS")
    print("="*60)

    # 2. Define encyclopedic seed prompts to test general knowledge/grammar
    test_prompts = [
        "La capital de España es",
        "La historia de la literatura",
        "El sistema solar es un"
    ]

    # 3. Generation loop
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\nTest Prompt #{i}: '{prompt}'")
        
        # Tokenize the input prompt
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        # Generate text using sampling for natural variety
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=60,                  # Length of the generation
                do_sample=True,                 # Enable sampling to avoid rigid text
                top_k=50,                       # Limits pool to top 50 likely tokens
                top_p=0.92,                     # Nucleus sampling for diversity
                temperature=0.7,                # Controls randomness (lower = more predictable)
                no_repeat_ngram_size=2,         # Prevents the model from getting stuck in loops
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode and print the result
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"👉 Generated Output:\n{generated_text}")
        print("-" * 40)

if __name__ == "__main__":
    test_baseline_model()