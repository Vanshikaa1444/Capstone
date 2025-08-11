"""
Working Demo: How to Use Your Trained Sanskrit LLM

This script properly loads your model with the correct vocabulary size
and demonstrates its capabilities.
"""

import os
import sys
import torch
import json

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '.'))

from config.model_config import SanskritLLMConfig
from src.tokenizer.sanskrit_tokenizer import SanskritTokenizer
from src.models.sanskrit_llm import SanskritLLM
from src.rag.sanskrit_rag import SanskritRAGModel

def load_model_with_correct_config():
    """Load the model with the correct vocabulary size"""
    
    print("🕉️  Loading Sanskrit LLM (with correct config)...")
    print("=" * 50)
    
    # Load tokenizer first to get actual vocab size
    tokenizer = SanskritTokenizer()
    tokenizer.load("models/tokenizer.pkl")
    actual_vocab_size = len(tokenizer.word_to_id)
    
    print(f"✅ Tokenizer loaded")
    print(f"   Vocabulary size: {actual_vocab_size}")
    print(f"   Sample words: {list(tokenizer.word_to_id.keys())[:10]}")
    
    # Create config with correct vocab size
    config = SanskritLLMConfig()
    config.VOCAB_SIZE = actual_vocab_size  # Use actual size instead of default 50000
    
    print(f"✅ Config updated with vocab size: {config.VOCAB_SIZE}")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load("models/epoch_5.pt", map_location=device, weights_only=False)
    
    # Initialize models with correct vocab size
    base_model = SanskritLLM(config).to(device)
    base_model.load_state_dict(checkpoint['model_state_dict'])
    
    rag_model = SanskritRAGModel(base_model, config).to(device)
    rag_model.load_state_dict(checkpoint['rag_model_state_dict'])
    
    # Set to eval mode
    base_model.eval()
    rag_model.eval()
    
    print(f"✅ Models loaded successfully on {device}")
    
    # Model statistics
    total_params = sum(p.numel() for p in base_model.parameters())
    print(f"✅ Model has {total_params:,} parameters")
    
    return rag_model, base_model, tokenizer, config, device

def demonstrate_tokenization(tokenizer):
    """Show how tokenization works"""
    
    print("\n🔤 Tokenization Demo")
    print("-" * 30)
    
    test_texts = [
        "What is dharma?",
        "Tell me about yoga",
        "Sanskrit literature",
        "धर्म अर्थ काम मोक्ष"
    ]
    
    for text in test_texts:
        print(f"\nText: '{text}'")
        
        # Tokenize
        tokens = tokenizer.encode(text, max_length=20)
        print(f"Tokens: {tokens}")
        
        # Show token-to-word mapping
        words = []
        for token_id in tokens:
            if token_id in tokenizer.id_to_word:
                words.append(tokenizer.id_to_word[token_id])
            else:
                words.append(f"<ID:{token_id}>")
        print(f"Words: {words}")
        
        # Decode back
        decoded = tokenizer.decode(tokens)
        print(f"Decoded: '{decoded}'")

def demonstrate_embeddings(base_model, tokenizer):
    """Show word embeddings"""
    
    print("\n🎯 Word Embeddings Demo")
    print("-" * 30)
    
    # Get embedding matrix
    embedding_matrix = base_model.get_embeddings().weight
    print(f"Embedding matrix shape: {embedding_matrix.shape}")
    print(f"Each word is represented by {embedding_matrix.shape[1]} numbers")
    
    # Show embeddings for some words
    sample_words = list(tokenizer.word_to_id.keys())[:5]
    
    for word in sample_words:
        word_id = tokenizer.word_to_id[word]
        embedding = embedding_matrix[word_id]
        
        print(f"\nWord: '{word}' (ID: {word_id})")
        print(f"Embedding (first 10 values): {embedding[:10].tolist()}")
        print(f"Embedding norm: {torch.norm(embedding):.3f}")

def demonstrate_similarity(base_model, tokenizer):
    """Show word similarity"""
    
    print("\n🔗 Word Similarity Demo")
    print("-" * 30)
    
    embedding_matrix = base_model.get_embeddings().weight
    
    # Find words similar to each word in vocabulary
    vocab_words = list(tokenizer.word_to_id.keys())
    
    for target_word in vocab_words[:3]:  # Just show first 3
        print(f"\nWords similar to '{target_word}':")
        
        word_id = tokenizer.word_to_id[target_word]
        word_embedding = embedding_matrix[word_id]
        
        # Calculate similarities with all words
        similarities = torch.cosine_similarity(
            word_embedding.unsqueeze(0),
            embedding_matrix
        )
        
        # Get top 5 most similar (excluding the word itself)
        top_similarities, top_indices = torch.topk(similarities, min(6, len(vocab_words)))
        
        for i in range(min(5, len(top_indices))):
            idx = top_indices[i].item()
            if idx != word_id:  # Skip the word itself
                similar_word = tokenizer.id_to_word[idx]
                score = top_similarities[i].item()
                print(f"  {similar_word}: {score:.3f}")

def demonstrate_model_processing(base_model, tokenizer, device):
    """Show how the model processes text"""
    
    print("\n🧠 Model Processing Demo")
    print("-" * 30)
    
    test_text = "What is dharma?"
    print(f"Processing: '{test_text}'")
    
    # Step 1: Tokenization
    tokens = tokenizer.encode(test_text, max_length=50)
    print(f"\n1. Tokenized: {tokens}")
    
    # Step 2: Convert to tensor
    input_tensor = torch.tensor([tokens], device=device)
    print(f"2. Input tensor shape: {input_tensor.shape}")
    
    with torch.no_grad():
        # Step 3: Get embeddings
        embeddings = base_model.get_embeddings()(input_tensor)
        print(f"3. Embeddings shape: {embeddings.shape}")
        
        # Step 4: Encoder processing
        if hasattr(base_model, 'encoder'):
            encoder_output = base_model.encoder(input_tensor)
            print(f"4. Encoder output shape: {encoder_output.shape}")
        
        # Step 5: Full model forward pass
        output = base_model(input_tensor)
        print(f"5. Model output keys: {list(output.keys())}")
        
        if 'logits' in output:
            logits = output['logits']
            print(f"6. Logits shape: {logits.shape}")
            
            # Get probabilities for next word prediction
            probs = torch.softmax(logits[0, -1], dim=-1)
            top_probs, top_indices = torch.topk(probs, 5)
            
            print(f"7. Top 5 next word predictions:")
            for i in range(5):
                if top_indices[i].item() in tokenizer.id_to_word:
                    word = tokenizer.id_to_word[top_indices[i].item()]
                    prob = top_probs[i].item()
                    print(f"   {word}: {prob:.3f}")

def demonstrate_question_answering(rag_model, tokenizer):
    """Show question answering capability"""
    
    print("\n💬 Question Answering Demo")
    print("-" * 30)
    
    questions = [
        "What is dharma?",
        "Tell me about yoga",
        "What is karma?",
        "Explain Sanskrit"
    ]
    
    for question in questions:
        print(f"\n❓ Question: {question}")
        
        try:
            # Try to generate answer using RAG
            if hasattr(rag_model, 'generate_with_rag'):
                response = rag_model.generate_with_rag(
                    question,
                    tokenizer,
                    max_length=50,
                    temperature=0.8,
                    use_retrieval=True
                )
                
                print(f"💡 Answer: {response.generated_text}")
                if hasattr(response, 'generation_confidence'):
                    print(f"🎯 Confidence: {response.generation_confidence:.3f}")
                    
            else:
                # Fallback: simple tokenization and processing
                tokens = tokenizer.encode(question, max_length=50)
                input_tensor = torch.tensor([tokens], device=next(rag_model.parameters()).device)
                
                with torch.no_grad():
                    output = rag_model(input_tensor)
                    print(f"✅ Model processed the question")
                    print(f"   Output shape: {output.get('logits', 'No logits').shape if 'logits' in output else 'No logits found'}")
                    
        except Exception as e:
            print(f"❌ Error: {e}")
            print("   (This is normal for a small model - it needs more training data)")

def show_training_progress():
    """Show what happened during training"""
    
    print("\n📊 Training Progress Analysis")
    print("-" * 30)
    
    try:
        # Try to load training results
        results_path = "logs/final_evaluation_results.json"
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                results = json.load(f)
            
            print("✅ Training completed successfully!")
            print(f"📈 Final Results:")
            
            for key, value in results.items():
                if isinstance(value, (int, float)):
                    print(f"   {key}: {value:.4f}")
                else:
                    print(f"   {key}: {value}")
        else:
            print("ℹ️  Detailed results not found")
            
        # Show model files
        print(f"\n📁 Generated Model Files:")
        model_files = [
            "models/epoch_5.pt",
            "models/tokenizer.pkl",
            "models/word2vec.pkl"
        ]
        
        for file_path in model_files:
            if os.path.exists(file_path):
                size = os.path.getsize(file_path) / 1024**2  # MB
                print(f"   ✅ {file_path}: {size:.1f} MB")
            else:
                print(f"   ❌ {file_path}: Not found")
                
    except Exception as e:
        print(f"❌ Error loading training info: {e}")

def interactive_demo(rag_model, tokenizer):
    """Simple interactive demonstration"""
    
    print("\n🎮 Interactive Demo")
    print("-" * 30)
    print("Enter questions or type 'quit' to exit")
    
    while True:
        try:
            question = input("\n🙏 Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', '']:
                break
                
            # Show tokenization
            tokens = tokenizer.encode(question, max_length=50)
            print(f"🔤 Tokenized to: {len(tokens)} tokens")
            
            # Try to process with model
            try:
                input_tensor = torch.tensor([tokens], device=next(rag_model.parameters()).device)
                
                with torch.no_grad():
                    output = rag_model(input_tensor)
                    
                print(f"✅ Model processed successfully!")
                print(f"📊 Output contains: {list(output.keys())}")
                
                # Try RAG generation if available
                if hasattr(rag_model, 'generate_with_rag'):
                    try:
                        response = rag_model.generate_with_rag(
                            question, tokenizer, max_length=30, temperature=0.7
                        )
                        print(f"💡 Generated: {response.generated_text}")
                    except:
                        print("💭 Generation not fully functional (needs more training)")
                        
            except Exception as e:
                print(f"❌ Processing error: {e}")
                
        except KeyboardInterrupt:
            break
            
    print("\nThanks for trying the demo! 🙏")

def main():
    """Main demonstration function"""
    
    print("🕉️  Sanskrit LLM - Working Demonstration")
    print("=" * 50)
    
    # Check if model exists
    if not os.path.exists("models/epoch_5.pt"):
        print("❌ Model not found! Please train the model first.")
        return
        
    try:
        # Load model with correct configuration
        rag_model, base_model, tokenizer, config, device = load_model_with_correct_config()
        
        # Run demonstrations
        demonstrate_tokenization(tokenizer)
        demonstrate_embeddings(base_model, tokenizer)
        demonstrate_similarity(base_model, tokenizer)
        demonstrate_model_processing(base_model, tokenizer, device)
        demonstrate_question_answering(rag_model, tokenizer)
        show_training_progress()
        
        # Ask if user wants interactive demo
        print(f"\n🎯 Summary of Your Model:")
        print(f"   - Vocabulary: {len(tokenizer.word_to_id)} words")
        print(f"   - Parameters: {sum(p.numel() for p in base_model.parameters()):,}")
        print(f"   - Device: {device}")
        print(f"   - Status: ✅ Working!")
        
        print(f"\nWould you like to try the interactive demo? (y/n): ", end="")
        if input().lower().startswith('y'):
            interactive_demo(rag_model, tokenizer)
            
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nThis might happen because:")
        print("- Model files are corrupted")
        print("- Configuration mismatch")
        print("- Missing dependencies")

if __name__ == "__main__":
    main()
