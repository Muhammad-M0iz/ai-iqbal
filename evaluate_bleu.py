import torch
import tiktoken
import os
import nltk
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu
from src.model_def import GPTLanguageModel, device, block_size

# Download NLTK data if needed
nltk.download('punkt_tab')

# Load NLTK sentence tokenizer
from nltk.tokenize import sent_tokenize

# --- 1. Load Model & Tokenizer ---
print(f"Loading model on: {device}")
model = GPTLanguageModel()
model = model.to(device)
enc = tiktoken.get_encoding("gpt2")

# Load Weights
weights_path = 'models/iqbal_gpt_final.pth'

if os.path.exists(weights_path):
    model.load_state_dict(torch.load(weights_path, map_location=device))
    print("Weights loaded successfully.")
else:
    print(f"WARNING: {weights_path} not found. Using untrained model.")

model.eval()

# --- 2. Load Reference Text ---
with open('data/allama_iqbal.txt', 'r', encoding='utf-8') as f:
    reference_text = f.read()

# Tokenize into sentences
reference_sentences = sent_tokenize(reference_text)[:10]  # Take first 10 for simplicity

# --- 3. Generate Text Function ---
def generate_text(start_text, max_length=200, temperature=0.7):
    if not start_text.startswith("\n"):
        start_text = "\n" + start_text

    context_idx = torch.tensor(enc.encode(start_text), dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        for _ in range(max_length):
            idx_cond = context_idx[:, -block_size:]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :]

            # Repetition penalty
            for token_id in set(context_idx[0].tolist()):
                logits[0, token_id] /= 1.1

            logits = logits / temperature
            v, _ = torch.topk(logits, 50)
            logits[logits < v[:, [-1]]] = -float('Inf')
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            context_idx = torch.cat((context_idx, idx_next), dim=1)

    generated = enc.decode(context_idx[0].tolist())
    return generated

# --- 4. Generate Hypotheses ---
start_prompt = "O Divine One"
generated_text = generate_text(start_prompt, max_length=500)
generated_sentences = sent_tokenize(generated_text)[:10]  # Take first 10 generated sentences

# --- 5. Compute BLEU Score ---
# Prepare references: list of lists, each inner list is references for that hypothesis
# For simplicity, use the same reference_sentences for all hypotheses
references = [reference_sentences for _ in generated_sentences]
hypotheses = generated_sentences

bleu_score = corpus_bleu(references, hypotheses)
print(f"Corpus BLEU Score: {bleu_score}")

# Also compute individual sentence BLEU
for i, (hyp, refs) in enumerate(zip(hypotheses, references)):
    sent_bleu = sentence_bleu(refs, hyp)
    print(f"Sentence {i+1} BLEU: {sent_bleu}")

print("\nGenerated Text Sample:")
print(generated_text[:500])

"""
Weights loaded successfully.
Corpus BLEU Score: 0.7493389122339056
Sentence 1 BLEU: 0.6630445491510308
Sentence 2 BLEU: 0.7583655837718116
Sentence 3 BLEU: 0.8193275157734115
Sentence 4 BLEU: 0.7514244083419912
Sentence 5 BLEU: 0.7354433151894282
Sentence 6 BLEU: 0.8139801458791407
Sentence 7 BLEU: 0.6594889488077099
Sentence 8 BLEU: 0.7779612354306783
Sentence 9 BLEU: 0.7217578581318369
Sentence 10 BLEU: 0.5767741504672228

Generated Text Sample:

O Divine One I am not the picture of my poetry,
I am as well as the message of the East.
What is a world's soul,
The stars and ecstasy, it is the essence of thought
We are devoid of the earth-illuminating,
It is a little-the ocean's fire on the morning of an edge.
That light that is the heart's eye
But in the sky, is free from the body of the rose.
Thy heart is the secret of the universe,
A person who seeks to search for the old age.
I have seen their own blood; if thou art a stranger.
Do not s
(.venv) PS C:\Users\muham\Desktop\ai-project>

"""