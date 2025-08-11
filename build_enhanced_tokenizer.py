"""
Enhanced Sanskrit Tokenizer Builder
Build a vocabulary of 5000+ words instead of 32 characters
"""

import os
import json
import pickle
import re
from collections import Counter

class EnhancedSanskritTokenizer:
    def __init__(self, vocab_size=5000):
        self.vocab_size = vocab_size
        self.word_to_id = {}
        self.id_to_word = {}
        self.special_tokens = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', '[BOS]', '[EOS]']
        self.vocab_built = False
        
    def tokenize_text(self, text):
        """Enhanced tokenization for Sanskrit and English text"""
        if not text:
            return []
        
        # Normalize text
        text = text.strip().lower()
        
        # Split into words and preserve Sanskrit characters
        # This regex keeps Sanskrit characters together and splits English words
        tokens = []
        
        # Find Sanskrit words (Devanagari script)
        sanskrit_pattern = r'[\u0900-\u097F]+'
        sanskrit_matches = list(re.finditer(sanskrit_pattern, text))
        
        last_end = 0
        for match in sanskrit_matches:
            # Add English words before Sanskrit
            before_sanskrit = text[last_end:match.start()]
            if before_sanskrit.strip():
                english_words = re.findall(r'\b\w+\b', before_sanskrit)
                tokens.extend(english_words)
            
            # Add Sanskrit word as single token
            sanskrit_word = match.group()
            tokens.append(sanskrit_word)
            last_end = match.end()
        
        # Add remaining English words
        remaining = text[last_end:]
        if remaining.strip():
            english_words = re.findall(r'\b\w+\b', remaining)
            tokens.extend(english_words)
        
        return [token for token in tokens if len(token) > 0]
    
    def build_vocabulary_from_data(self, qa_pairs_file="data/enhanced/enhanced_qa_pairs.json"):
        """Build vocabulary from collected QA pairs"""
        print("🔤 Building Enhanced Vocabulary...")
        print("=" * 30)
        
        if not os.path.exists(qa_pairs_file):
            print(f"❌ QA pairs file not found: {qa_pairs_file}")
            print("Please run collect_enhanced_data.py first!")
            return False
        
        # Load QA pairs
        with open(qa_pairs_file, 'r', encoding='utf-8') as f:
            qa_pairs = json.load(f)
        
        print(f"📚 Loaded {len(qa_pairs)} QA pairs")
        
        # Count word frequencies
        word_freq = Counter()
        
        for pair in qa_pairs:
            # Tokenize question and answer
            question_tokens = self.tokenize_text(pair['question'])
            answer_tokens = self.tokenize_text(pair['answer'])
            
            # Update frequency count
            word_freq.update(question_tokens)
            word_freq.update(answer_tokens)
        
        print(f"📊 Found {len(word_freq)} unique words")
        print(f"📊 Total tokens: {sum(word_freq.values())}")
        
        # Build vocabulary with special tokens + most frequent words
        print(f"🏗️  Building vocabulary (size: {self.vocab_size})...")
        
        # Start with special tokens
        vocab_list = self.special_tokens.copy()
        
        # Add most frequent words (excluding special tokens)
        available_slots = self.vocab_size - len(self.special_tokens)
        most_common_words = word_freq.most_common(available_slots)
        
        for word, freq in most_common_words:
            if word not in vocab_list:  # Avoid duplicates
                vocab_list.append(word)
        
        # Create word-to-id mapping
        self.word_to_id = {word: i for i, word in enumerate(vocab_list)}
        self.id_to_word = {i: word for word, i in self.word_to_id.items()}
        
        print(f"✅ Vocabulary built: {len(self.word_to_id)} words")
        
        # Show vocabulary statistics
        print(f"\n📊 Vocabulary Statistics:")
        print(f"   Special tokens: {len(self.special_tokens)}")
        print(f"   Regular words: {len(self.word_to_id) - len(self.special_tokens)}")
        print(f"   Total size: {len(self.word_to_id)}")
        
        # Show sample words
        print(f"\n🔍 Sample vocabulary (first 20 words):")
        for i, word in enumerate(list(self.word_to_id.keys())[:20]):
            print(f"   {i:2d}: '{word}'")
        
        # Show most frequent words
        print(f"\n🔥 Most frequent words:")
        for word, freq in most_common_words[:10]:
            print(f"   '{word}': {freq} times")
        
        # Check for Sanskrit words
        sanskrit_words = [word for word in self.word_to_id.keys() 
                         if re.search(r'[\u0900-\u097F]', word)]
        print(f"\n🕉️  Sanskrit words in vocabulary: {len(sanskrit_words)}")
        if sanskrit_words:
            print(f"   Examples: {sanskrit_words[:5]}")
        
        self.vocab_built = True
        return True
    
    def encode(self, text, max_length=512):
        """Encode text to token IDs with enhanced vocabulary"""
        if not self.vocab_built:
            print("❌ Vocabulary not built! Call build_vocabulary_from_data() first.")
            return []
        
        tokens = self.tokenize_text(text)
        
        # Add special tokens
        token_ids = [self.word_to_id['[BOS]']]
        
        # Convert words to IDs
        for token in tokens[:max_length-2]:  # Reserve space for BOS and EOS
            if token in self.word_to_id:
                token_ids.append(self.word_to_id[token])
            else:
                token_ids.append(self.word_to_id['[UNK]'])
        
        # Add end token
        token_ids.append(self.word_to_id['[EOS]'])
        
        # Pad to max_length
        while len(token_ids) < max_length:
            token_ids.append(self.word_to_id['[PAD]'])
        
        return token_ids[:max_length]
    
    def decode(self, token_ids):
        """Decode token IDs back to text"""
        if not self.vocab_built:
            return ""
        
        words = []
        for token_id in token_ids:
            if token_id in self.id_to_word:
                word = self.id_to_word[token_id]
                if word not in ['[PAD]', '[BOS]', '[EOS]']:
                    words.append(word)
            else:
                words.append('[UNK]')
        
        return ' '.join(words)
    
    def save(self, filepath="models/enhanced_tokenizer.pkl"):
        """Save the enhanced tokenizer"""
        if not self.vocab_built:
            print("❌ Cannot save: vocabulary not built!")
            return False
        
        # Create models directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        tokenizer_data = {
            'vocab_size': self.vocab_size,
            'word_to_id': self.word_to_id,
            'id_to_word': self.id_to_word,
            'special_tokens': self.special_tokens,
            'vocab_built': self.vocab_built
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(tokenizer_data, f)
        
        print(f"✅ Enhanced tokenizer saved to: {filepath}")
        print(f"   Size: {os.path.getsize(filepath) / 1024:.1f} KB")
        return True
    
    def load(self, filepath="models/enhanced_tokenizer.pkl"):
        """Load the enhanced tokenizer"""
        if not os.path.exists(filepath):
            print(f"❌ Tokenizer file not found: {filepath}")
            return False
        
        with open(filepath, 'rb') as f:
            tokenizer_data = pickle.load(f)
        
        self.vocab_size = tokenizer_data['vocab_size']
        self.word_to_id = tokenizer_data['word_to_id']
        self.id_to_word = tokenizer_data['id_to_word']
        self.special_tokens = tokenizer_data['special_tokens']
        self.vocab_built = tokenizer_data['vocab_built']
        
        print(f"✅ Enhanced tokenizer loaded from: {filepath}")
        print(f"   Vocabulary size: {len(self.word_to_id)}")
        return True
    
    def test_tokenizer(self):
        """Test the enhanced tokenizer with sample texts"""
        print(f"\n🧪 Testing Enhanced Tokenizer")
        print("=" * 30)
        
        test_texts = [
            "What is dharma?",
            "Tell me about yoga and meditation.",
            "dharma karma yoga",
            "Sanskrit is an ancient language",
            "धर्म अर्थ काम मोक्ष",
            "योग meditation and spiritual practice"
        ]
        
        for text in test_texts:
            print(f"\nText: '{text}'")
            
            # Tokenize
            tokens = self.tokenize_text(text)
            print(f"Tokens: {tokens}")
            
            # Encode
            encoded = self.encode(text, max_length=20)
            print(f"Encoded: {encoded[:10]}...")  # Show first 10 IDs
            
            # Decode
            decoded = self.decode(encoded)
            print(f"Decoded: '{decoded}'")
            
            # Check vocabulary coverage
            unknown_count = sum(1 for token in tokens if token not in self.word_to_id)
            coverage = (len(tokens) - unknown_count) / len(tokens) * 100 if tokens else 0
            print(f"Coverage: {coverage:.1f}% ({len(tokens)-unknown_count}/{len(tokens)} words known)")

def main():
    """Main function to build enhanced tokenizer"""
    print("🚀 Enhanced Sanskrit Tokenizer Builder")
    print("=" * 40)
    
    # Check if enhanced data exists
    qa_file = "data/enhanced/enhanced_qa_pairs.json"
    if not os.path.exists(qa_file):
        print("❌ Enhanced QA data not found!")
        print("Please run: python collect_enhanced_data.py first")
        return False
    
    # Create enhanced tokenizer
    print("🔤 Creating enhanced tokenizer...")
    tokenizer = EnhancedSanskritTokenizer(vocab_size=5000)
    
    # Build vocabulary
    success = tokenizer.build_vocabulary_from_data(qa_file)
    if not success:
        print("❌ Failed to build vocabulary!")
        return False
    
    # Test tokenizer
    tokenizer.test_tokenizer()
    
    # Save tokenizer
    save_path = "models/enhanced_tokenizer.pkl"
    success = tokenizer.save(save_path)
    
    if success:
        print(f"\n✨ Enhanced Tokenizer Complete!")
        print("=" * 30)
        print(f"📊 Vocabulary size: {len(tokenizer.word_to_id)}")
        print(f"💾 Saved to: {save_path}")
        print(f"\n🔥 Improvement over original:")
        print(f"   Original: 32 characters")
        print(f"   Enhanced: {len(tokenizer.word_to_id)} words")
        print(f"   Improvement: {len(tokenizer.word_to_id)/32:.1f}x larger!")
        
        print(f"\n🔥 Next steps:")
        print(f"   1. Run: python train_enhanced_model.py")
        print(f"   2. Test with: python test_enhanced_model.py")
        
        return True
    else:
        print("❌ Failed to save tokenizer!")
        return False

if __name__ == "__main__":
    main()
