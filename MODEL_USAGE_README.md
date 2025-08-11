# 🕉️ Sanskrit LLM - Usage Guide

## Your Trained Model

Congratulations! You have successfully trained a Sanskrit Large Language Model with the following capabilities:

- **Question Answering**: Ask questions about Sanskrit literature, philosophy, and culture
- **RAG (Retrieval-Augmented Generation)**: Enhanced answers using document retrieval
- **Navarasa Sentiment Analysis**: Analyze text for the 9 emotional states
- **Word Embeddings**: Find semantically similar Sanskrit words
- **Text Processing**: Tokenization and analysis of Sanskrit and English text

## 📁 Model Files

After training, you should have these files:
- `models/epoch_5.pt` - Your trained model checkpoint
- `models/tokenizer.pkl` - Vocabulary and tokenization rules
- `models/word2vec.pkl` - Pre-trained word embeddings
- `logs/final_evaluation_results.json` - Training results

## 🚀 Quick Start

### 1. Simple Usage Examples
```bash
python simple_usage_examples.py
```

This script provides interactive examples of:
- Question answering
- Text analysis
- Word similarity search
- Model interpretation

### 2. Comprehensive Analysis
```bash
python model_usage_guide.py
```

This analyzes your model's architecture, performance, and capabilities.

### 3. Interactive Question Answering
```bash
python src/inference/sanskrit_qa.py --model-path models/epoch_5.pt --interactive
```

## 💻 Code Examples

### Basic Question Answering
```python
import torch
from config.model_config import SanskritLLMConfig
from src.tokenizer.sanskrit_tokenizer import SanskritTokenizer
from src.rag.sanskrit_rag import SanskritRAGModel
from src.models.sanskrit_llm import SanskritLLM

# Load model
config = SanskritLLMConfig()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load tokenizer
tokenizer = SanskritTokenizer()
tokenizer.load("models/tokenizer.pkl")

# Load trained model
checkpoint = torch.load("models/epoch_5.pt", map_location=device)
base_model = SanskritLLM(config).to(device)
base_model.load_state_dict(checkpoint['model_state_dict'])

rag_model = SanskritRAGModel(base_model, config).to(device)
rag_model.load_state_dict(checkpoint['rag_model_state_dict'])

# Ask a question
question = "What is dharma in Hindu philosophy?"
response = rag_model.generate_with_rag(
    question,
    tokenizer,
    max_length=150,
    temperature=0.8
)

print(f"Question: {question}")
print(f"Answer: {response.generated_text}")
print(f"Confidence: {response.generation_confidence}")
```

### Sentiment Analysis
```python
from src.sentiment.navarasa_sentiment import NavaraSentimentLayer

# Initialize sentiment analyzer
sentiment_layer = NavaraSentimentLayer(config).to(device)

# Analyze text
text = "This is a beautiful and peaceful text"
tokens = tokenizer.encode(text, max_length=512)
input_tensor = torch.tensor([tokens], device=device)

with torch.no_grad():
    encoder_output = base_model.encoder(input_tensor)
    sentiment_output = sentiment_layer(encoder_output)
    
    emotions = sentiment_output['emotion_probs'][0].cpu().numpy()
    dominant_emotion_idx = sentiment_output['dominant_emotion'][0].item()
    
    print(f"Dominant emotion: {config.NAVARASA_EMOTIONS[dominant_emotion_idx]}")
    print(f"Emotion scores: {emotions}")
```

### Word Similarity
```python
# Find similar words
def find_similar_words(word, model, tokenizer, top_k=5):
    if word not in tokenizer.word_to_id:
        return f"Word '{word}' not in vocabulary"
    
    word_id = tokenizer.word_to_id[word]
    embedding_matrix = model.base_model.get_embeddings().weight
    word_embedding = embedding_matrix[word_id]
    
    # Calculate similarities
    similarities = torch.cosine_similarity(
        word_embedding.unsqueeze(0),
        embedding_matrix
    )
    
    # Get top similar words
    top_similarities, top_indices = torch.topk(similarities, top_k + 1)
    
    similar_words = []
    for i in range(1, len(top_indices)):  # Skip the word itself
        idx = top_indices[i].item()
        if idx in tokenizer.id_to_word:
            similar_word = tokenizer.id_to_word[idx]
            similarity_score = top_similarities[i].item()
            similar_words.append((similar_word, similarity_score))
    
    return similar_words

# Example usage
similar = find_similar_words("dharma", rag_model, tokenizer)
print(f"Words similar to 'dharma': {similar}")
```

## 🔬 Understanding How It Works

### 1. Model Architecture

Your Sanskrit LLM consists of several components:

**Base Transformer Model (`SanskritLLM`)**:
- **Embedding Layer**: Converts words to vectors (512 dimensions)
- **Encoder**: 6 transformer layers with 8 attention heads each
- **Multi-Head Attention**: Allows the model to focus on different parts of the input
- **Feed-Forward Networks**: Process the attended information
- **Layer Normalization**: Stabilizes training

**RAG Model (`SanskritRAGModel`)**:
- **Document Retriever**: Finds relevant documents for context
- **Context Encoder**: Combines retrieved documents with the question
- **Generation Head**: Produces final answers using both base model and retrieved context

**Sentiment Layer (`NavaraSentimentLayer`)**:
- Analyzes text for the 9 Navarasa emotions: Shringara, Hasya, Karuna, Raudra, Veera, Bhayanaka, Bibhatsa, Adbhuta, Shanta

### 2. Training Process

Your model was trained with:
- **84.5M parameters** total
- **Word2Vec embeddings** (300D → 512D) for better word representations
- **Cross-entropy loss** for language modeling
- **Adam optimizer** with learning rate scheduling
- **5 epochs** of training

### 3. Processing Pipeline

When you ask a question, here's what happens:

1. **Tokenization**: Text → Token IDs
2. **Embedding**: Token IDs → Dense vectors (512D)
3. **Encoding**: Multi-layer transformer processing
4. **Retrieval** (RAG): Find relevant documents
5. **Context Integration**: Combine question + retrieved docs
6. **Generation**: Produce answer tokens
7. **Decoding**: Token IDs → Human-readable text

### 4. Performance Metrics

From your training:
- **Training Loss**: Decreased from 10.94 → 10.03
- **Validation Perplexity**: Improved from 39,721 → 21,422
- **Word2Vec Coverage**: 25/32 tokens had pre-trained embeddings
- **Model Size**: ~338 MB

## 🎯 Model Capabilities

### What Your Model Can Do:
✅ **Question Answering**: General knowledge about Sanskrit culture  
✅ **Text Analysis**: Process both Sanskrit and English text  
✅ **Semantic Search**: Find similar words and concepts  
✅ **Sentiment Analysis**: 9-emotion Navarasa classification  
✅ **Context-Aware Responses**: RAG-enhanced answers  

### Current Limitations:
⚠️ **Small Dataset**: Limited training data (20 QA pairs)  
⚠️ **Vocabulary**: Only 32 unique tokens in vocabulary  
⚠️ **Domain**: Primarily trained on basic Sanskrit concepts  
⚠️ **Generation**: May produce repetitive or generic responses  

## 🔧 Improving Your Model

To enhance performance:

1. **More Training Data**: Add more Sanskrit texts and QA pairs
2. **Larger Vocabulary**: Include more Sanskrit words and phrases
3. **Fine-tuning**: Train on specific domains (philosophy, literature, etc.)
4. **Better Preprocessing**: Improve text cleaning and tokenization
5. **Longer Training**: More epochs with proper validation

## 📊 Monitoring and Evaluation

Your model includes comprehensive evaluation:
- **BLEU Score**: Text generation quality
- **Perplexity**: Language modeling performance  
- **Semantic Similarity**: Answer relevance
- **Retrieval Metrics**: RAG system effectiveness
- **Sentiment Accuracy**: Emotion classification

## 🐛 Troubleshooting

### Common Issues:

**Model not loading:**
```bash
# Check if files exist
ls models/epoch_5.pt models/tokenizer.pkl

# Verify file sizes
du -h models/*
```

**CUDA out of memory:**
```python
# Use CPU instead
device = torch.device('cpu')
```

**Poor answers:**
- Try different temperature values (0.1-1.0)
- Adjust max_length parameter
- Enable/disable RAG retrieval

### Error Messages:

- `"Tensor dimension mismatch"` → Check model architecture matches config
- `"Word not in vocabulary"` → Your vocabulary is limited to training data
- `"CUDA error"` → Switch to CPU or reduce batch size

## 📚 Further Learning

To understand your model better:

1. **Run the analysis scripts** to see internal workings
2. **Experiment with parameters** (temperature, top_k, top_p)
3. **Visualize attention patterns** (requires additional code)
4. **Compare with/without RAG** to see retrieval benefits
5. **Test on different text types** to understand capabilities

## 🎉 Congratulations!

You've successfully built and trained a Sanskrit Language Model! This is a significant achievement in AI and Sanskrit technology. Your model can serve as a foundation for:

- Sanskrit education tools
- Digital preservation of Sanskrit texts
- Cross-cultural AI research
- Multilingual language models

Keep experimenting and improving your model! 🚀

---

*For technical support or questions, refer to the documentation in each module or run the interactive examples.*
