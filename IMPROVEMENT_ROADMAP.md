# 🚀 Sanskrit LLM Improvement Roadmap
## Making Your System Fully Functional

Your model currently works for basic analysis but needs improvements for full functionality. Here's a prioritized roadmap to transform it into a production-ready Sanskrit LLM.

---

## 🎯 Current Status vs Target

### ✅ **What Works Now:**
- ✅ Model architecture (8 layers, 59M parameters)
- ✅ Basic tokenization and embeddings
- ✅ Word similarity analysis
- ✅ Model loading and inference

### ❌ **What Needs Improvement:**
- ❌ Text generation (returns empty strings)
- ❌ Vocabulary too small (32 → need 5,000+)
- ❌ Training data insufficient (20 → need 1,000+)
- ❌ Character-level → need word/subword level
- ❌ No proper generation strategy

---

## 📊 **Priority Roadmap**

### 🏆 **PHASE 1: Foundation Fixes (High Impact, 1-2 weeks)**

#### 1.1 Expand Vocabulary (CRITICAL)
**Current**: 32 characters
**Target**: 5,000-10,000 words
**Impact**: 🔥🔥🔥🔥🔥

**Implementation:**
```python
# Enhanced Sanskrit Tokenizer
class EnhancedSanskritTokenizer:
    def __init__(self, vocab_size=8000):
        self.vocab_size = vocab_size
        self.word_to_id = {}
        self.id_to_word = {}
        
    def build_vocabulary_from_texts(self, texts):
        # Count word frequencies
        word_freq = {}
        for text in texts:
            words = self.tokenize_sanskrit(text)
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # Keep top words + special tokens
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        vocab_words = [word for word, freq in sorted_words[:self.vocab_size-7]]
        
        # Build vocabulary
        special_tokens = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', '[BOS]', '[EOS]']
        self.vocabulary = special_tokens + vocab_words
```

#### 1.2 Collect More Training Data (CRITICAL)
**Current**: 20 QA pairs
**Target**: 1,000+ texts, 500+ QA pairs
**Impact**: 🔥🔥🔥🔥🔥

**Data Sources:**
- Sanskrit digital libraries
- Bhagavad Gita, Upanishads, Puranas
- Sanskrit Wikipedia articles
- Academic Sanskrit texts
- Philosophy and religious texts

#### 1.3 Fix Text Generation (HIGH)
**Current**: Empty output
**Target**: Coherent text generation
**Impact**: 🔥🔥🔥🔥

**Implementation:**
```python
# Improved Generation Method
def generate_text(self, prompt, max_length=100, temperature=0.8):
    self.eval()
    
    tokens = self.tokenizer.encode(prompt)
    input_ids = torch.tensor([tokens])
    
    generated = []
    
    for _ in range(max_length):
        with torch.no_grad():
            outputs = self(input_ids)
            logits = outputs['logits'][0, -1, :]
            
            # Apply temperature
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            
            # Sample next token
            next_token = torch.multinomial(probs, 1)
            
            generated.append(next_token.item())
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
            
            # Stop at end token
            if next_token.item() == self.tokenizer.word_to_id.get('[EOS]', -1):
                break
    
    return self.tokenizer.decode(generated)
```

---

### 🎯 **PHASE 2: Architecture Improvements (Medium Impact, 2-3 weeks)**

#### 2.1 Better Tokenization Strategy
**Current**: Character-level
**Target**: Subword tokenization (BPE/WordPiece)
**Impact**: 🔥🔥🔥🔥

#### 2.2 Implement Beam Search
**Current**: Greedy decoding
**Target**: Beam search with multiple candidates
**Impact**: 🔥🔥🔥

#### 2.3 Add Attention Visualization
**Target**: Understand what model focuses on
**Impact**: 🔥🔥

---

### 🎨 **PHASE 3: Advanced Features (3-4 weeks)**

#### 3.1 Better RAG Implementation
**Current**: Basic retrieval
**Target**: Semantic search with context ranking
**Impact**: 🔥🔥🔥

#### 3.2 Sentiment Integration
**Current**: Separate component
**Target**: Emotion-aware generation
**Impact**: 🔥🔥

#### 3.3 Multi-lingual Support
**Target**: Sanskrit-English-Hindi code-switching
**Impact**: 🔥🔥

---

## 🛠️ **Implementation Plan**

### **Step 1: Quick Vocabulary Fix (This Week)**

Create enhanced data processor:

```python
# File: src/data/enhanced_data_processor.py
import requests
import re
from collections import Counter

class SanskritDataCollector:
    def __init__(self):
        self.texts = []
        
    def download_gita(self):
        """Download Bhagavad Gita text"""
        url = "https://raw.githubusercontent.com/vedic-parthasarathy/gita/master/bhagavad_gita.txt"
        try:
            response = requests.get(url)
            return response.text
        except:
            return None
    
    def download_upanishads(self):
        """Download Upanishad texts"""
        # Add multiple sources
        pass
    
    def clean_sanskrit_text(self, text):
        """Clean and normalize Sanskrit text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Keep Sanskrit characters, basic punctuation
        text = re.sub(r'[^\u0900-\u097F\u0020-\u007F]', '', text)
        
        return text.strip()
    
    def generate_qa_pairs(self, texts):
        """Generate question-answer pairs from texts"""
        qa_pairs = []
        
        # Rule-based QA generation
        for text in texts:
            sentences = text.split('।')  # Sanskrit sentence separator
            for sentence in sentences:
                if len(sentence.split()) > 5:  # Meaningful sentences
                    # Generate different question types
                    qa_pairs.extend(self.create_questions_from_sentence(sentence))
        
        return qa_pairs
    
    def create_questions_from_sentence(self, sentence):
        """Create multiple question types from a sentence"""
        questions = []
        
        # What is X?
        words = sentence.split()
        for word in words:
            if len(word) > 3:
                q = f"What is {word}?"
                questions.append({"question": q, "answer": sentence})
        
        # Tell me about X
        if len(words) > 2:
            topic = words[0]
            q = f"Tell me about {topic}"
            questions.append({"question": q, "answer": sentence})
        
        return questions[:3]  # Limit per sentence
```

### **Step 2: Data Collection Script**

```python
# File: collect_sanskrit_data.py
import os
import json
from src.data.enhanced_data_processor import SanskritDataCollector

def main():
    collector = SanskritDataCollector()
    
    print("🔍 Collecting Sanskrit texts...")
    
    # Collect from multiple sources
    all_texts = []
    
    # Bhagavad Gita
    gita_text = collector.download_gita()
    if gita_text:
        all_texts.append(gita_text)
        print("✅ Bhagavad Gita collected")
    
    # Local Sanskrit files
    sanskrit_dir = "sanskrit/texts"
    if os.path.exists(sanskrit_dir):
        for file in os.listdir(sanskrit_dir):
            if file.endswith('.txt'):
                with open(os.path.join(sanskrit_dir, file), 'r', encoding='utf-8') as f:
                    all_texts.append(f.read())
                print(f"✅ {file} collected")
    
    # Clean texts
    cleaned_texts = []
    for text in all_texts:
        cleaned = collector.clean_sanskrit_text(text)
        cleaned_texts.append(cleaned)
    
    # Generate QA pairs
    qa_pairs = collector.generate_qa_pairs(cleaned_texts)
    
    print(f"📚 Collected {len(cleaned_texts)} texts")
    print(f"❓ Generated {len(qa_pairs)} QA pairs")
    
    # Save enhanced dataset
    os.makedirs("data/enhanced", exist_ok=True)
    
    with open("data/enhanced/texts.json", 'w', encoding='utf-8') as f:
        json.dump(cleaned_texts, f, ensure_ascii=False, indent=2)
    
    with open("data/enhanced/qa_pairs.json", 'w', encoding='utf-8') as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)
    
    print("✅ Enhanced dataset saved!")

if __name__ == "__main__":
    main()
```

### **Step 3: Enhanced Tokenizer**

```python
# File: src/tokenizer/enhanced_sanskrit_tokenizer.py
import pickle
import re
from collections import Counter

class EnhancedSanskritTokenizer:
    def __init__(self, vocab_size=8000):
        self.vocab_size = vocab_size
        self.word_to_id = {}
        self.id_to_word = {}
        self.special_tokens = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', '[BOS]', '[EOS]']
        
    def tokenize_text(self, text):
        """Better tokenization with word and character level"""
        # Split by spaces and punctuation
        words = re.findall(r'\S+', text)
        
        tokens = []
        for word in words:
            # For Sanskrit words, keep as whole words
            if re.search(r'[\u0900-\u097F]', word):
                tokens.append(word)
            else:
                # For English, split into characters if not in vocab
                if word in self.word_to_id:
                    tokens.append(word)
                else:
                    tokens.extend(list(word))
        
        return tokens
    
    def build_vocab_from_files(self, text_files):
        """Build vocabulary from text files"""
        word_freq = Counter()
        
        for file_path in text_files:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
                tokens = self.tokenize_text(text)
                word_freq.update(tokens)
        
        # Select most frequent words
        most_common = word_freq.most_common(self.vocab_size - len(self.special_tokens))
        
        # Build vocabulary
        self.word_to_id = {token: i for i, token in enumerate(self.special_tokens)}
        
        for word, freq in most_common:
            if word not in self.word_to_id:
                self.word_to_id[word] = len(self.word_to_id)
        
        self.id_to_word = {i: word for word, i in self.word_to_id.items()}
        
        print(f"✅ Built vocabulary: {len(self.word_to_id)} words")
        return self.word_to_id
    
    def encode(self, text, max_length=512):
        """Encode text to token IDs"""
        tokens = self.tokenize_text(text)
        
        # Add special tokens
        token_ids = [self.word_to_id['[BOS]']]
        
        for token in tokens[:max_length-2]:
            if token in self.word_to_id:
                token_ids.append(self.word_to_id[token])
            else:
                token_ids.append(self.word_to_id['[UNK]'])
        
        token_ids.append(self.word_to_id['[EOS]'])
        
        # Pad to max_length
        while len(token_ids) < max_length:
            token_ids.append(self.word_to_id['[PAD]'])
        
        return token_ids[:max_length]
    
    def decode(self, token_ids):
        """Decode token IDs back to text"""
        words = []
        for token_id in token_ids:
            if token_id in self.id_to_word:
                word = self.id_to_word[token_id]
                if word not in ['[PAD]', '[BOS]', '[EOS]']:
                    words.append(word)
        
        return ' '.join(words)
```

### **Step 4: Improved Training Script**

```python
# File: enhanced_training.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import json
from tqdm import tqdm

def enhanced_training():
    print("🚀 Enhanced Sanskrit LLM Training")
    
    # 1. Load enhanced data
    with open("data/enhanced/qa_pairs.json", 'r', encoding='utf-8') as f:
        qa_pairs = json.load(f)
    
    print(f"📚 Loaded {len(qa_pairs)} QA pairs")
    
    # 2. Build enhanced tokenizer
    from src.tokenizer.enhanced_sanskrit_tokenizer import EnhancedSanskritTokenizer
    
    tokenizer = EnhancedSanskritTokenizer(vocab_size=8000)
    
    # Collect all text for vocabulary
    all_texts = []
    for pair in qa_pairs:
        all_texts.append(pair['question'])
        all_texts.append(pair['answer'])
    
    # Save texts to temporary files for vocab building
    with open("temp_texts.txt", 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_texts))
    
    # Build vocabulary
    tokenizer.build_vocab_from_files(["temp_texts.txt"])
    
    # 3. Update model config
    from config.model_config import SanskritLLMConfig
    config = SanskritLLMConfig()
    config.VOCAB_SIZE = len(tokenizer.word_to_id)
    config.MAX_EPOCHS = 10  # More training
    config.LEARNING_RATE = 5e-5  # Lower learning rate
    
    print(f"📊 Model config updated:")
    print(f"   Vocabulary: {config.VOCAB_SIZE}")
    print(f"   Epochs: {config.MAX_EPOCHS}")
    
    # 4. Initialize new model
    from src.models.sanskrit_llm import SanskritLLM
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SanskritLLM(config).to(device)
    
    # 5. Prepare enhanced dataset
    class EnhancedSanskritDataset:
        def __init__(self, qa_pairs, tokenizer, max_length=256):
            self.data = qa_pairs
            self.tokenizer = tokenizer
            self.max_length = max_length
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            pair = self.data[idx]
            
            # Encode question and answer
            question_ids = self.tokenizer.encode(pair['question'], self.max_length//2)
            answer_ids = self.tokenizer.encode(pair['answer'], self.max_length//2)
            
            # Combine for sequence-to-sequence
            input_ids = question_ids + answer_ids
            
            return {
                'input_ids': torch.tensor(input_ids),
                'labels': torch.tensor(answer_ids)
            }
    
    # 6. Create data loader
    dataset = EnhancedSanskritDataset(qa_pairs, tokenizer)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    # 7. Train with better strategy
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    
    model.train()
    
    for epoch in range(config.MAX_EPOCHS):
        epoch_loss = 0
        
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            
            outputs = model(input_ids)
            
            # Calculate loss
            if 'logits' in outputs:
                logits = outputs['logits']
                loss = nn.CrossEntropyLoss()(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1)
                )
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}")
        
        # Save checkpoint
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'tokenizer': tokenizer,
            'config': config,
            'epoch': epoch
        }, f"models/enhanced_epoch_{epoch+1}.pt")
    
    print("✅ Enhanced training completed!")

if __name__ == "__main__":
    enhanced_training()
```

---

## 📋 **Implementation Timeline**

### **Week 1: Data & Vocabulary**
- [ ] Run data collection script
- [ ] Build enhanced tokenizer with 8K vocabulary
- [ ] Test new tokenizer on sample texts

### **Week 2: Model Training**
- [ ] Implement enhanced training script
- [ ] Train for 10+ epochs with larger dataset
- [ ] Implement proper text generation

### **Week 3: Generation Improvements**
- [ ] Add beam search decoding
- [ ] Implement temperature and top-k sampling
- [ ] Add generation quality metrics

### **Week 4: Integration & Testing**
- [ ] Integrate all improvements
- [ ] Create comprehensive evaluation
- [ ] Build production-ready interface

---

## 🎯 **Expected Improvements**

After implementing this roadmap:

### **Before → After**
- Vocabulary: 32 → 8,000 tokens ✅
- Training Data: 20 → 1,000+ samples ✅
- Text Generation: Empty → Coherent sentences ✅
- Question Answering: None → Meaningful responses ✅
- Model Capability: Analysis only → Full generative AI ✅

### **Success Metrics**
- [ ] Generate coherent 50+ word responses
- [ ] Answer Sanskrit-related questions accurately
- [ ] Achieve BLEU score > 0.3
- [ ] Response relevance > 80%
- [ ] User satisfaction with generated content

---

## 🚀 **Quick Start Commands**

```bash
# Step 1: Collect data
python collect_sanskrit_data.py

# Step 2: Enhanced training
python enhanced_training.py

# Step 3: Test improvements
python test_enhanced_model.py

# Step 4: Interactive demo
python enhanced_demo.py
```

This roadmap will transform your Sanskrit LLM from a basic analyzer into a fully functional generative AI system capable of meaningful Sanskrit text generation and question answering!
