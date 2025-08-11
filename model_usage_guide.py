"""
Complete Guide: How to Use and Understand Your Sanskrit LLM

This script demonstrates:
1. How to load and use your trained model
2. How the model components work together
3. How to interpret the model's outputs
4. How to analyze the model's internal workings
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
import json
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '.'))

from config.model_config import SanskritLLMConfig
from src.tokenizer.sanskrit_tokenizer import SanskritTokenizer
from src.models.sanskrit_llm import SanskritLLM
from src.rag.sanskrit_rag import SanskritRAGModel
from src.sentiment.navarasa_sentiment import NavaraSentimentLayer

class SanskritLLMAnalyzer:
    """
    Comprehensive analyzer for understanding your Sanskrit LLM
    """
    
    def __init__(self, model_path: str = "models/epoch_5.pt"):
        self.config = SanskritLLMConfig()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        
        print("🕉️  Sanskrit LLM Model Analyzer")
        print("=" * 50)
        print(f"Device: {self.device}")
        print(f"Model Path: {self.model_path}")
        print("=" * 50)
        
        # Load components
        self.load_model_components()
        
    def load_model_components(self):
        """Load all model components"""
        print("\n📥 Loading Model Components...")
        
        try:
            # Load tokenizer
            tokenizer_path = "models/tokenizer.pkl"
            if os.path.exists(tokenizer_path):
                self.tokenizer = SanskritTokenizer()
                self.tokenizer.load(tokenizer_path)
                print(f"✅ Tokenizer loaded (vocab size: {len(self.tokenizer.word_to_id)})")
            else:
                print("❌ Tokenizer not found!")
                return
            
            # Load model checkpoint
            if os.path.exists(self.model_path):
                checkpoint = torch.load(self.model_path, map_location=self.device)
                print(f"✅ Checkpoint loaded from {self.model_path}")
                
                # Initialize models
                self.base_model = SanskritLLM(self.config).to(self.device)
                self.rag_model = SanskritRAGModel(self.base_model, self.config).to(self.device)
                self.sentiment_layer = NavaraSentimentLayer(self.config).to(self.device)
                
                # Load state dictionaries
                if 'model_state_dict' in checkpoint:
                    self.base_model.load_state_dict(checkpoint['model_state_dict'])
                    print("✅ Base model state loaded")
                
                if 'rag_model_state_dict' in checkpoint:
                    self.rag_model.load_state_dict(checkpoint['rag_model_state_dict'])
                    print("✅ RAG model state loaded")
                
                # Set to evaluation mode
                self.base_model.eval()
                self.rag_model.eval()
                self.sentiment_layer.eval()
                
                print("✅ All models loaded successfully!")
                
            else:
                print(f"❌ Model checkpoint not found at {self.model_path}!")
                return
                
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            return
            
    def analyze_model_architecture(self):
        """Analyze and display model architecture"""
        print("\n🏗️  Model Architecture Analysis")
        print("=" * 50)
        
        # Count parameters
        base_params = sum(p.numel() for p in self.base_model.parameters())
        base_trainable = sum(p.numel() for p in self.base_model.parameters() if p.requires_grad)
        
        rag_params = sum(p.numel() for p in self.rag_model.parameters())
        rag_trainable = sum(p.numel() for p in self.rag_model.parameters() if p.requires_grad)
        
        print(f"📊 Base Model:")
        print(f"  - Total Parameters: {base_params:,}")
        print(f"  - Trainable Parameters: {base_trainable:,}")
        
        print(f"\n📊 RAG Model:")
        print(f"  - Total Parameters: {rag_params:,}")
        print(f"  - Trainable Parameters: {rag_trainable:,}")
        
        print(f"\n📊 Configuration:")
        print(f"  - Vocabulary Size: {self.config.VOCAB_SIZE}")
        print(f"  - Hidden Size: {self.config.HIDDEN_SIZE}")
        print(f"  - Number of Layers: {self.config.NUM_LAYERS}")
        print(f"  - Number of Heads: {self.config.NUM_HEADS}")
        print(f"  - Embedding Dimension: {self.config.EMBEDDING_DIM}")
        print(f"  - Max Sequence Length: {self.config.MAX_SEQUENCE_LENGTH}")
        
        # Model components
        print(f"\n🧩 Model Components:")
        for name, module in self.base_model.named_children():
            params = sum(p.numel() for p in module.parameters())
            print(f"  - {name}: {params:,} parameters")
            
    def demonstrate_tokenization(self, text: str = "धर्मो रक्षति रक्षितः"):
        """Demonstrate how tokenization works"""
        print(f"\n🔤 Tokenization Demonstration")
        print("=" * 50)
        
        print(f"Input Text: '{text}'")
        
        # Tokenize
        tokens = self.tokenizer.encode(text, max_length=50)
        print(f"Token IDs: {tokens}")
        
        # Decode back
        decoded = self.tokenizer.decode(tokens)
        print(f"Decoded Text: '{decoded}'")
        
        # Show individual tokens
        print(f"\nToken Breakdown:")
        for i, token_id in enumerate(tokens):
            if token_id in self.tokenizer.id_to_word:
                word = self.tokenizer.id_to_word[token_id]
                print(f"  {i}: {token_id} -> '{word}'")
            else:
                print(f"  {i}: {token_id} -> <UNK>")
                
        return tokens
        
    def analyze_attention_patterns(self, text: str = "धर्मो रक्षति रक्षितः"):
        """Analyze attention patterns in the model"""
        print(f"\n👁️  Attention Pattern Analysis")
        print("=" * 50)
        
        try:
            # Tokenize input
            tokens = self.tokenizer.encode(text, max_length=50)
            input_tensor = torch.tensor([tokens], device=self.device)
            
            print(f"Analyzing text: '{text}'")
            print(f"Input shape: {input_tensor.shape}")
            
            with torch.no_grad():
                # Get encoder output with attention weights
                encoder_output = self.base_model.encoder(input_tensor)
                
                print(f"Encoder output shape: {encoder_output.shape}")
                
                # If the model has attention weights accessible
                if hasattr(self.base_model.encoder, 'layers'):
                    print(f"Number of encoder layers: {len(self.base_model.encoder.layers)}")
                    
                    # Try to get attention from first layer
                    try:
                        # This is a simplified example - actual attention extraction 
                        # would depend on your specific model implementation
                        layer = self.base_model.encoder.layers[0]
                        if hasattr(layer, 'self_attention'):
                            print("✅ Attention mechanism found in model")
                        else:
                            print("ℹ️  Attention weights not directly accessible")
                    except:
                        print("ℹ️  Attention analysis requires model modifications")
                        
        except Exception as e:
            print(f"❌ Error in attention analysis: {e}")
            
    def demonstrate_embeddings(self, words: List[str] = ["धर्म", "अर्थ", "काम", "मोक्ष"]):
        """Demonstrate word embeddings"""
        print(f"\n🎯 Word Embeddings Demonstration")
        print("=" * 50)
        
        try:
            embedding_matrix = self.base_model.get_embeddings().weight
            print(f"Embedding matrix shape: {embedding_matrix.shape}")
            
            word_embeddings = {}
            similarities = {}
            
            for word in words:
                if word in self.tokenizer.word_to_id:
                    word_id = self.tokenizer.word_to_id[word]
                    embedding = embedding_matrix[word_id]
                    word_embeddings[word] = embedding
                    print(f"✅ Found embedding for '{word}' (ID: {word_id})")
                else:
                    print(f"❌ Word '{word}' not in vocabulary")
                    
            # Compute similarities between words
            if len(word_embeddings) > 1:
                print(f"\n📊 Similarity Matrix:")
                words_found = list(word_embeddings.keys())
                
                for i, word1 in enumerate(words_found):
                    for j, word2 in enumerate(words_found):
                        if i <= j:
                            sim = torch.cosine_similarity(
                                word_embeddings[word1].unsqueeze(0),
                                word_embeddings[word2].unsqueeze(0)
                            ).item()
                            print(f"  {word1} ↔ {word2}: {sim:.3f}")
                            
        except Exception as e:
            print(f"❌ Error in embedding analysis: {e}")
            
    def demonstrate_question_answering(self, question: str = "What is dharma?"):
        """Demonstrate question answering process"""
        print(f"\n💬 Question Answering Demonstration")
        print("=" * 50)
        
        print(f"Question: '{question}'")
        
        try:
            # Step 1: Tokenization
            print(f"\n1️⃣ Tokenization:")
            question_tokens = self.tokenizer.encode(question, max_length=512)
            print(f"   Tokens: {question_tokens}")
            
            # Step 2: Model forward pass
            print(f"\n2️⃣ Model Processing:")
            input_tensor = torch.tensor([question_tokens], device=self.device)
            
            with torch.no_grad():
                # Base model output
                base_output = self.base_model(input_tensor)
                print(f"   Base model output keys: {list(base_output.keys())}")
                
                if 'logits' in base_output:
                    logits_shape = base_output['logits'].shape
                    print(f"   Logits shape: {logits_shape}")
                    
                # RAG model output
                rag_output = self.rag_model(input_tensor)
                print(f"   RAG model output keys: {list(rag_output.keys())}")
                
            # Step 3: Generate response (simplified)
            print(f"\n3️⃣ Response Generation:")
            try:
                if hasattr(self.rag_model, 'generate_with_rag'):
                    response = self.rag_model.generate_with_rag(
                        question,
                        self.tokenizer,
                        max_length=100,
                        temperature=0.8
                    )
                    
                    print(f"   Generated Response: '{response.generated_text}'")
                    print(f"   Confidence: {response.generation_confidence:.3f}")
                    print(f"   Retrieved Documents: {len(response.retrieved_documents)}")
                else:
                    print("   ℹ️  Direct generation method not available")
                    
            except Exception as e:
                print(f"   ❌ Generation error: {e}")
                
        except Exception as e:
            print(f"❌ Error in QA demonstration: {e}")
            
    def demonstrate_sentiment_analysis(self, text: str = "अत्यंत सुंदर और शांतिपूर्ण"):
        """Demonstrate Navarasa sentiment analysis"""
        print(f"\n😊 Navarasa Sentiment Analysis")
        print("=" * 50)
        
        print(f"Text: '{text}'")
        
        try:
            # Tokenize
            tokens = self.tokenizer.encode(text, max_length=512)
            input_tensor = torch.tensor([tokens], device=self.device)
            
            with torch.no_grad():
                # Get encoder output
                encoder_output = self.base_model.encoder(input_tensor)
                
                # Sentiment analysis
                sentiment_output = self.sentiment_layer(encoder_output)
                
                print(f"\n📊 Emotion Analysis:")
                emotion_probs = sentiment_output['emotion_probs'][0].cpu().numpy()
                dominant_emotion_idx = sentiment_output['dominant_emotion'][0].item()
                emotion_intensity = sentiment_output['emotion_intensity'][0].item()
                
                print(f"Dominant Emotion: {self.config.NAVARASA_EMOTIONS[dominant_emotion_idx]}")
                print(f"Emotion Intensity: {emotion_intensity:.3f}")
                
                print(f"\nAll Emotions:")
                for i, emotion in enumerate(self.config.NAVARASA_EMOTIONS):
                    prob = emotion_probs[i]
                    bar = "█" * int(prob * 20)
                    print(f"  {emotion:12}: {prob:.3f} {bar}")
                    
        except Exception as e:
            print(f"❌ Error in sentiment analysis: {e}")
            
    def model_comparison(self):
        """Compare different model components"""
        print(f"\n⚖️  Model Component Comparison")
        print("=" * 50)
        
        test_question = "What is the meaning of life?"
        
        try:
            print(f"Test Question: '{test_question}'")
            
            # Tokenize
            tokens = self.tokenizer.encode(test_question, max_length=512)
            input_tensor = torch.tensor([tokens], device=self.device)
            
            with torch.no_grad():
                # Base model
                print(f"\n🔹 Base Model Output:")
                base_output = self.base_model(input_tensor)
                if 'logits' in base_output:
                    base_probs = torch.softmax(base_output['logits'][0, -1], dim=-1)
                    top_base = torch.topk(base_probs, 5)
                    
                    print(f"  Top 5 predicted tokens:")
                    for i, (prob, idx) in enumerate(zip(top_base.values, top_base.indices)):
                        if idx.item() in self.tokenizer.id_to_word:
                            word = self.tokenizer.id_to_word[idx.item()]
                            print(f"    {i+1}. {word}: {prob:.3f}")
                
                # RAG model
                print(f"\n🔹 RAG Model Output:")
                rag_output = self.rag_model(input_tensor)
                print(f"  Output keys: {list(rag_output.keys())}")
                
                if 'retrieval_confidence' in rag_output:
                    conf = rag_output['retrieval_confidence'][0].item()
                    print(f"  Retrieval confidence: {conf:.3f}")
                    
        except Exception as e:
            print(f"❌ Error in model comparison: {e}")
            
    def performance_analysis(self):
        """Analyze model performance characteristics"""
        print(f"\n📈 Performance Analysis")
        print("=" * 50)
        
        try:
            # Memory usage
            if torch.cuda.is_available():
                memory_allocated = torch.cuda.memory_allocated(self.device) / 1024**2
                memory_cached = torch.cuda.memory_reserved(self.device) / 1024**2
                print(f"🖥️  GPU Memory:")
                print(f"  Allocated: {memory_allocated:.1f} MB")
                print(f"  Cached: {memory_cached:.1f} MB")
            else:
                print(f"🖥️  Running on CPU")
                
            # Model size
            model_size = sum(p.numel() * p.element_size() for p in self.base_model.parameters()) / 1024**2
            print(f"📦 Model Size: {model_size:.1f} MB")
            
            # Inference speed test
            print(f"\n⚡ Speed Test:")
            test_input = torch.randint(0, self.config.VOCAB_SIZE, (1, 50), device=self.device)
            
            import time
            times = []
            for _ in range(10):
                start = time.time()
                with torch.no_grad():
                    _ = self.base_model(test_input)
                end = time.time()
                times.append(end - start)
                
            avg_time = np.mean(times)
            std_time = np.std(times)
            print(f"  Average inference time: {avg_time*1000:.1f} ± {std_time*1000:.1f} ms")
            
        except Exception as e:
            print(f"❌ Error in performance analysis: {e}")
            
    def save_analysis_report(self, filename: str = "model_analysis_report.txt"):
        """Save a comprehensive analysis report"""
        print(f"\n💾 Saving Analysis Report")
        print("=" * 50)
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("Sanskrit LLM Model Analysis Report\n")
                f.write("=" * 40 + "\n\n")
                
                # Model info
                f.write("Model Information:\n")
                f.write(f"- Model Path: {self.model_path}\n")
                f.write(f"- Device: {self.device}\n")
                f.write(f"- Vocabulary Size: {len(self.tokenizer.word_to_id)}\n")
                
                # Configuration
                f.write(f"\nConfiguration:\n")
                for attr in dir(self.config):
                    if not attr.startswith('_') and attr.isupper():
                        value = getattr(self.config, attr)
                        f.write(f"- {attr}: {value}\n")
                        
                # Parameters
                base_params = sum(p.numel() for p in self.base_model.parameters())
                f.write(f"\nParameters:\n")
                f.write(f"- Total Parameters: {base_params:,}\n")
                
                f.write(f"\nGenerated on: {torch.datetime.datetime.now()}\n")
                
            print(f"✅ Report saved to {filename}")
            
        except Exception as e:
            print(f"❌ Error saving report: {e}")
            
    def run_complete_analysis(self):
        """Run all analysis functions"""
        print("\n🚀 Running Complete Model Analysis...")
        
        # Run all analysis functions
        self.analyze_model_architecture()
        self.demonstrate_tokenization()
        self.analyze_attention_patterns()
        self.demonstrate_embeddings()
        self.demonstrate_question_answering()
        self.demonstrate_sentiment_analysis()
        self.model_comparison()
        self.performance_analysis()
        self.save_analysis_report()
        
        print("\n✨ Analysis Complete!")
        print("=" * 50)
        print("Your Sanskrit LLM is now analyzed and ready to use!")
        print("Key capabilities:")
        print("- ✅ Question Answering with RAG")
        print("- ✅ Navarasa Sentiment Analysis")
        print("- ✅ Word Similarity Search")
        print("- ✅ Sanskrit Text Processing")
        print("=" * 50)


def main():
    """Main function to run the analyzer"""
    
    # Check if model exists
    model_path = "models/epoch_5.pt"
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("Please train the model first using train_sanskrit_llm.py")
        return
        
    # Create analyzer and run analysis
    analyzer = SanskritLLMAnalyzer(model_path)
    analyzer.run_complete_analysis()
    
    # Interactive demonstration
    print(f"\n🎮 Interactive Mode")
    print("Would you like to test the model interactively? (y/n): ", end="")
    
    try:
        response = input().lower().strip()
        if response in ['y', 'yes']:
            # Simple interactive testing
            while True:
                print(f"\nEnter a command:")
                print("1. 'qa <question>' - Ask a question")
                print("2. 'sentiment <text>' - Analyze sentiment")
                print("3. 'embed <word>' - Show word embedding")
                print("4. 'quit' - Exit")
                
                user_input = input("Command: ").strip()
                
                if user_input.lower() == 'quit':
                    break
                elif user_input.startswith('qa '):
                    question = user_input[3:]
                    analyzer.demonstrate_question_answering(question)
                elif user_input.startswith('sentiment '):
                    text = user_input[10:]
                    analyzer.demonstrate_sentiment_analysis(text)
                elif user_input.startswith('embed '):
                    word = user_input[6:]
                    analyzer.demonstrate_embeddings([word])
                else:
                    print("Unknown command. Try again.")
                    
    except KeyboardInterrupt:
        print("\n\nExiting...")


if __name__ == "__main__":
    main()
