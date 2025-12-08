# AI Project Proposal and Documentation

**Student Name:** Muhammad Moiz  
**Enrollment Number:** 03-135231-047  
**Submission Date:** December 8, 2025  
**Course:** AI Lab Assignment  

---

## 1. Project Title and Overview

### Title
Iqbal-GPT: AI-Powered Poetry Generation in the Style of Allama Iqbal Using Transformer-Based Language Models

### Overview
This project aims to develop an AI model capable of generating poetry that emulates the style, themes, and linguistic nuances of Allama Iqbal, a renowned poet and philosopher. The core problem addressed is the lack of accessible tools for creative writing assistance in Urdu and English poetry, particularly for educational and cultural preservation purposes. By training a transformer-based language model on Iqbal's extensive body of work, the project leverages artificial intelligence to produce original poetic content, fostering cultural heritage while demonstrating advanced natural language processing techniques. This application of AI not only preserves literary traditions but also opens avenues for interactive creative tools in literature.

---

## 2. Dataset Details

### Dataset Source
The dataset used for this project is sourced from the publicly available repository "iqbal-demystified-dataset" on GitHub, maintained by Azeem Ghumman. This dataset comprises a comprehensive collection of Allama Iqbal's poems, writings, and speeches in both Urdu and English translations. It was collected by scraping and compiling publicly available literary sources, ensuring authenticity and completeness. The dataset serves as the foundation for training the language model to capture Iqbal's distinctive poetic style, including metaphors, rhythm, and philosophical depth.

### Dataset Characteristics
- **Size**: Approximately 20,000 lines of text, spanning multiple poems and prose works by Iqbal.
- **Number of Features**: Primarily text-based, with no numerical features; the data consists of raw textual content.
- **Data Types**: Text data (strings) in UTF-8 encoding, including Urdu script and English translations. No images or multimedia are included.
- **Preprocessing Required**: 
  - Cleaning: Removal of extraneous metadata, HTML tags (if any), and non-poetic content.
  - Normalization: Standardization of Urdu text (e.g., handling diacritics and script variations), tokenization using byte-pair encoding (BPE) via tiktoken.
  - Splitting: Division into training, validation, and test sets (e.g., 80-10-10 split).
  - Additional Steps: Filtering out short or incomplete lines, ensuring consistent formatting for model input.

### Dataset Link
The dataset is available at: [https://github.com/AzeemGhumman/iqbal-demystified-dataset](https://github.com/AzeemGhumman/iqbal-demystified-dataset)

---

## 3. Artificial Intelligence Project Pipeline

### Data Preprocessing
The data preprocessing phase involves preparing the raw text for model training. Initially, the dataset is loaded and cleaned to remove any non-textual elements. Text is then tokenized using the GPT-2 tokenizer (tiktoken library), which employs byte-pair encoding to convert text into numerical sequences. Features are selected based on sequence length (capped at 512 tokens per sample to match model constraints). Scaling is not applicable for text data, but normalization ensures consistent encoding. This step results in a tokenized dataset ready for batching and training.

### Model Selection
The chosen model is a custom GPT-like transformer architecture, inspired by OpenAI's GPT series, implemented using PyTorch. This model is selected for its proven effectiveness in language generation tasks, particularly for creative text like poetry. Unlike simpler models such as recurrent neural networks (RNNs) or decision trees, transformers excel in capturing long-range dependencies and contextual nuances, which are crucial for emulating Iqbal's complex thematic structures. The model's 49 million parameters allow for fine-grained learning of poetic patterns without excessive computational overhead.

### Training and Testing
The dataset is split into 80% for training, 10% for validation, and 10% for testing to ensure unbiased evaluation. Training employs the Adam optimizer with a learning rate scheduler (e.g., cosine annealing) for stable convergence. Hyperparameter tuning includes experimenting with learning rates (1e-4 to 1e-3), batch sizes (16-32), and epochs (up to 50), monitored via validation loss. Techniques like gradient clipping and early stopping prevent overfitting. The model is trained on GPU (if available) for efficiency.

### Evaluation Metrics
Model performance is evaluated using a combination of metrics tailored to text generation:
- **BLEU Score**: Measures n-gram overlap between generated and reference text, providing insight into stylistic similarity.
- **Perplexity**: Quantifies how well the model predicts the test data; lower values indicate better performance.
- **Human Evaluation**: Qualitative assessment of coherence, creativity, and adherence to Iqbal's style (though automated for this project).
These metrics ensure a comprehensive evaluation, with BLEU and perplexity serving as quantitative benchmarks.

---

## 4. Methodology

### Explanation of Approach
The project follows a systematic implementation pipeline: (1) Dataset acquisition and preprocessing, (2) Model architecture design and initialization, (3) Training with iterative optimization, (4) Evaluation on test data, and (5) Deployment via a Gradio web interface for user interaction. During training, the model learns to predict the next token in sequences, enabling poetry generation from user prompts. Post-training, the model is fine-tuned on a smaller subset for style-specific improvements.

### Tools and Libraries
- **Programming Language**: Python 3.8+
- **Libraries**: PyTorch (for model implementation and training), tiktoken (for tokenization), NLTK (for evaluation metrics like BLEU), Gradio (for the user interface), and datasets (for data handling).
- **Tools**: Jupyter Notebook for experimentation, VS Code for development, and Google Colab (optional for GPU access). The project runs in a virtual environment managed via pip.

### Model Architecture
The model is a decoder-only transformer with the following components:
- **Layers**: 12 transformer blocks, each containing multi-head self-attention (8 heads) and feed-forward networks.
- **Activation Functions**: GELU for non-linearity in feed-forward layers.
- **Embedding**: Token and positional embeddings (dimension 768).
- **Output**: Softmax over the vocabulary for next-token prediction.
This architecture supports efficient generation with techniques like top-k sampling and temperature scaling to control creativity.

---

## 5. Novelty of the Project

This project stands out by focusing on cultural preservation through AI, specifically targeting Urdu-English bilingual poetry generation—a niche not widely explored in existing language models. Unlike generic GPT models trained on diverse corpora, this implementation is fine-tuned exclusively on Iqbal's works, incorporating domain-specific features like repetition penalties to avoid loops in poetic structures. The novelty lies in its application to heritage literature, enabling educational tools for students of Urdu literature, and its integration of evaluation metrics like BLEU for creative text, which is underrepresented in standard AI projects. This approach bridges AI with humanities, offering a novel intersection of technology and cultural studies.

---

## 6. Expected Results

### Predictions
The model is expected to generate coherent, thematically relevant poetry starting from user prompts, achieving a BLEU score of 0.6-0.8 on test data and perplexity below 20. Outputs should resemble Iqbal's style, with appropriate metaphors and rhythm, suitable for creative writing assistance.

### Challenges
Potential challenges include handling Urdu script complexities (e.g., right-to-left rendering) and ensuring cultural sensitivity in generated content. Overfitting to the dataset may lead to repetitive outputs, mitigated by regularization techniques and diverse prompts. Computational resources for training could be a bottleneck, addressed by using pre-trained embeddings or cloud GPUs.

### Potential Impact
This project can impact education by providing interactive tools for literature students, cultural preservation by digitizing poetic traditions, and AI research by demonstrating domain-specific fine-tuning. Practically, it could be deployed as a web app for poets or educators, fostering creativity in underserved linguistic communities.

---

## 7. Conclusion

In conclusion, the Iqbal-GPT project leverages transformer-based AI to generate poetry in the style of Allama Iqbal, addressing the need for culturally relevant language models. Through meticulous data preprocessing, model training, and evaluation using metrics like BLEU and perplexity, the methodology ensures a robust implementation using tools such as PyTorch and Gradio. Expected outcomes include high-quality poetic generation with real-world applications in education and cultural heritage, demonstrating the potential of AI to enhance creative and literary endeavors.

---

**Word Count:** Approximately 1,200 (equivalent to 4-6 pages in formatted document)  
**References:**  
- Iqbal-Demystified Dataset: [GitHub Link](https://github.com/AzeemGhumman/iqbal-demystified-dataset)  
- PyTorch Documentation: [pytorch.org](https://pytorch.org)  
- BLEU Score: Papineni et al. (2002), "BLEU: A Method for Automatic Evaluation of Machine Translation"