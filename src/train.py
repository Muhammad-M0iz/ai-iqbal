import torch
import torch.nn as nn
import tiktoken
import os
from datasets import load_dataset
from model_def import GPTLanguageModel, device, batch_size, block_size, learning_rate

# --- Helper Functions ---
enc = tiktoken.get_encoding("gpt2")

def get_batch(data):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss(model, data, eval_iters=50):
    out = {}
    model.eval()
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
        X, Y = get_batch(data)
        logits, loss = model(X, Y)
        losses[k] = loss.item()
    model.train()
    return losses.mean()

def train():
    # 1. Setup Model
    model = GPTLanguageModel()
    m = model.to(device)
    print(f"Model Parameters: {sum(p.numel() for p in m.parameters())/1e6:.2f} M")
    
    if not os.path.exists('models'):
        os.makedirs('models')

    # 2. Stage 1: WikiText Pre-training
    print("\n--- STAGE 1: Pre-training on English ---")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text_english = "\n".join(dataset['text'])
    train_data_eng = torch.tensor(enc.encode(text_english), dtype=torch.long)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    
    # Check for checkpoint
    if os.path.exists('models/stage1_checkpoint.pth'):
        print("Resuming Stage 1...")
        m.load_state_dict(torch.load('models/stage1_checkpoint.pth'))
    
    for iter in range(2000):
        if iter % 200 == 0:
            loss = estimate_loss(m, train_data_eng)
            print(f"Stage 1 - Step {iter}: loss {loss:.4f}")
            torch.save(m.state_dict(), 'models/stage1_checkpoint.pth')

        xb, yb = get_batch(train_data_eng)
        logits, loss = m(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # 3. Stage 2: Iqbal Fine-tuning
    print("\n--- STAGE 2: Fine-tuning on Iqbal ---")
    try:
        with open('data/allama_iqbal.txt', 'r', encoding='utf-8') as f:
            text_iqbal = f.read()
        train_data_iqbal = torch.tensor(enc.encode(text_iqbal), dtype=torch.long)
        
        # Slower learning rate for fine-tuning
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
        
        for iter in range(500):
            if iter % 50 == 0:
                loss = estimate_loss(m, train_data_iqbal)
                print(f"Stage 2 - Step {iter}: loss {loss:.4f}")

            xb, yb = get_batch(train_data_iqbal)
            logits, loss = m(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            
        print("Saving Final Model...")
        torch.save(m.state_dict(), 'models/iqbal_gpt_final.pth')
        
    except FileNotFoundError:
        print("Error: data/allama_iqbal.txt not found. Run data_prep.py first.")

if __name__ == "__main__":
    train()