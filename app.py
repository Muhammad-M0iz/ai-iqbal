import gradio as gr
import torch
from torch.nn import functional as F
import tiktoken
import os
from src.model_def import GPTLanguageModel, device, block_size

import utils.transport
import utils.session
# --- 1. Load Model & Tokenizer ---
print(f"Loading model on: {device}")
model = GPTLanguageModel()
model = model.to(device)
enc = tiktoken.get_encoding("gpt2")

# Load Weights
weights_path = 'models/iqbal_gpt_final.pth'

if os.path.exists(weights_path):
    # map_location ensures it works on CPU if GPU is missing
    model.load_state_dict(torch.load(weights_path, map_location=device))
    print("Weights loaded successfully.")
else:
    print(f"WARNING: {weights_path} not found. Using untrained model.")

model.eval()

# --- 2. The "Smart" Generation Logic (From Notebook) ---
def generate_poetry(start_text, temperature, max_length):
    # CRITICAL FIX 1: Add a newline if it's missing. 
    # The model was trained on lines starting with \n. Without it, quality drops.
    if not start_text.startswith("\n"):
        start_text = "\n" + start_text

    # Encode context
    context_idx = torch.tensor(enc.encode(start_text), dtype=torch.long, device=device).unsqueeze(0)
    
    with torch.no_grad():
        for _ in range(max_length):
            # Crop context if it gets too long
            idx_cond = context_idx[:, -block_size:]
            
            # Get predictions
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :] 
            
            # CRITICAL FIX 2: Repetition Penalty
            # This stops "garden's garden's garden" loops
            # We lower the score of words that are already in the context
            for token_id in set(context_idx[0].tolist()):
                logits[0, token_id] /= 1.1 # Mild penalty
            
            # Apply Temperature
            logits = logits / temperature 
            
            # Top-k sampling (Top 50) - Matches your Notebook
            v, _ = torch.topk(logits, 50)
            logits[logits < v[:, [-1]]] = -float('Inf')
            
            probs = F.softmax(logits, dim=-1)
            
            # Sample
            idx_next = torch.multinomial(probs, num_samples=1)
            context_idx = torch.cat((context_idx, idx_next), dim=1)
            
    return enc.decode(context_idx[0].tolist())

# --- 3. Gradio Interface ---
interface = gr.Interface(
    fn=generate_poetry,
    inputs=[
        gr.Textbox(
            lines=2, 
            placeholder="Enter a starting phrase (e.g., 'O Divine One')", 
            label="Start of Poem"
        ),
        gr.Slider(
            minimum=0.5, 
            maximum=1.2, 
            value=0.7,  # Defaulting to 0.7 as per your notebook success
            label="Creativity (Temperature)"
        ),
        gr.Slider(
            minimum=50, 
            maximum=500, 
            value=200, 
            step=10, 
            label="Length"
        )
    ],
    outputs=gr.Textbox(label="Generated Iqbal Poetry", lines=15),
    title="🤖 Iqbal-GPT: AI Poetry Generator",
    description="""
    **Final Year Project**
    A Transformer-based Language Model (49M Params) fine-tuned on Allama Iqbal's poetry.
    """
)

if __name__ == "__main__":
    interface.launch(share=True)