"""
Simple Usage Examples for Sanskrit LLM

This script shows basic ways to use your trained model.
"""

import os
import sys
import torch

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '.'))

from config.model_config import SanskritLLMConfig
from src.tokenizer.sanskrit_tokenizer import SanskritTokenizer
from src.models.sanskrit_llm import SanskritLLM
from src.rag.sanskrit_rag import SanskritRAGModel

def load_trained_model(model_path="models/epoch_5.pt"):
    """Load your trained Sanskrit LLM"""
    
    print("🕉️  Loading Sanskrit LLM...")
    
    config = SanskritLLMConfig()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load tokenizer
    tokenizer = SanskritTokenizer()
    tokenizer.load("models/tokenizer.pkl")
    print(f"✅ Tokenizer loaded (vocab: {len(tokenizer.word_to_id)} words)")
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    
    base_model = SanskritLLM(config).to(device)
    base_model.load_state_dict(checkpoint['model_state_dict'])
    
    rag_model = SanskritRAGModel(base_model, config).to(device)
    rag_model.load_state_dict(checkpoint['rag_model_state_dict'])
    
    base_model.eval()
    rag_model.eval()
    
    print(f"✅ Models loaded on {device}")
    
    return rag_model, tokenizer, config, device

def example_question_answering():
    """Example: Ask questions to the model"""
    
    print("\n📚 Question Answering Example")
    print("-" * 30)
    
    model, tokenizer, config, device = load_trained_model()
    
    questions = [
        "What is dharma?",
        "Tell me about Sanskrit literature",
        "What are the Vedas?",
        "Explain karma"
    ]
    
    for question in questions:
        print(f"\n❓ Question: {question}")
        
        try:
            # Use RAG model for better answers
            response = model.generate_with_rag(
                question,
                tokenizer,
                max_length=100,
                temperature=0.7,
                use_retrieval=True
            )
            
            print(f"💡 Answer: {response.generated_text}")
            print(f"🎯 Confidence: {response.generation_confidence:.2f}")
            
            if response.retrieved_documents:
                print(f"📖 Retrieved {len(response.retrieved_documents)} documents")
                
        except Exception as e:
            print(f"❌ Error: {e}")

def example_text_analysis():
    """Example: Analyze text with the model"""
    
    print("\n🔍 Text Analysis Example")
    print("-" * 30)
    
    model, tokenizer, config, device = load_trained_model()
    
    # Example texts
    texts = [
        "धर्मो रक्षति रक्षितः",
        "सत्यमेव जयते",
        "वसुधैव कुटुम्बकम्"
    ]
    
    for text in texts:
        print(f"\n📝 Text: {text}")
        
        # Tokenize
        tokens = tokenizer.encode(text, max_length=50)
        print(f"🔤 Tokens: {tokens}")
        
        # Get model representation
        input_tensor = torch.tensor([tokens], device=device)
        
        with torch.no_grad():
            output = model.base_model.encoder(input_tensor)
            print(f"🧠 Encoded shape: {output.shape}")
            
            # Get word embeddings for each token
            embeddings = model.base_model.get_embeddings()(input_tensor)
            print(f"📊 Embeddings shape: {embeddings.shape}")

def example_word_similarity():
    """Example: Find similar words"""
    
    print("\n🔗 Word Similarity Example")
    print("-" * 30)
    
    model, tokenizer, config, device = load_trained_model()
    
    target_words = ["धर्म", "अर्थ", "yoga", "karma"]
    
    # Get embedding matrix
    embedding_matrix = model.base_model.get_embeddings().weight
    
    for word in target_words:
        if word in tokenizer.word_to_id:
            print(f"\n🎯 Finding words similar to '{word}':")
            
            word_id = tokenizer.word_to_id[word]
            word_embedding = embedding_matrix[word_id]
            
            # Calculate similarities
            similarities = torch.cosine_similarity(
                word_embedding.unsqueeze(0),
                embedding_matrix
            )
            
            # Get top 5 similar words
            top_similarities, top_indices = torch.topk(similarities, 6)  # 6 to exclude the word itself
            
            for i in range(1, 6):  # Skip the word itself
                idx = top_indices[i].item()
                if idx in tokenizer.id_to_word:
                    similar_word = tokenizer.id_to_word[idx]
                    similarity_score = top_similarities[i].item()
                    print(f"  {similar_word}: {similarity_score:.3f}")
        else:
            print(f"❌ Word '{word}' not in vocabulary")

def example_model_interpretation():
    """Example: Interpret how the model works"""
    
    print("\n🔬 Model Interpretation Example")
    print("-" * 30)
    
    model, tokenizer, config, device = load_trained_model()
    
    # Model architecture overview
    print("🏗️  Model Architecture:")
    print(f"  - Vocabulary Size: {config.VOCAB_SIZE}")
    print(f"  - Hidden Size: {config.HIDDEN_SIZE}")
    print(f"  - Number of Layers: {config.NUM_LAYERS}")
    print(f"  - Number of Attention Heads: {config.NUM_HEADS}")
    
    # Parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n📊 Model Size:")
    print(f"  - Total Parameters: {total_params:,}")
    print(f"  - Trainable Parameters: {trainable_params:,}")
    print(f"  - Model Size: ~{total_params * 4 / 1024**2:.1f} MB")
    
    # Component analysis
    print(f"\n🧩 Model Components:")
    for name, module in model.base_model.named_children():
        params = sum(p.numel() for p in module.parameters())
        print(f"  - {name}: {params:,} parameters")
        
    # Example forward pass explanation
    print(f"\n🔄 How the Model Processes Text:")
    
    example_text = "What is dharma?"
    print(f"1. Input: '{example_text}'")
    
    # Step 1: Tokenization
    tokens = tokenizer.encode(example_text, max_length=50)
    print(f"2. Tokenization: {tokens}")
    
    # Step 2: Embedding
    input_tensor = torch.tensor([tokens], device=device)
    with torch.no_grad():
        embeddings = model.base_model.get_embeddings()(input_tensor)
        print(f"3. Embeddings: {embeddings.shape}")
        
        # Step 3: Encoder processing
        encoder_output = model.base_model.encoder(input_tensor)
        print(f"4. Encoder Output: {encoder_output.shape}")
        
        # Step 4: Attention and processing
        print(f"5. Multi-head Attention: {config.NUM_HEADS} heads process the sequence")
        print(f"6. Layer Normalization and Feed-forward networks")
        
        # Step 5: Output generation
        if hasattr(model.base_model, 'decoder'):
            print(f"7. Decoder generates response tokens")
        
        print(f"8. Final output converted back to text")

def simple_chat_example():
    """Simple chat interface example"""
    
    print("\n💬 Simple Chat Example")
    print("-" * 30)
    print("Type 'quit' to exit")
    
    model, tokenizer, config, device = load_trained_model()
    
    while True:
        try:
            question = input("\n🙏 Ask a question: ").strip()
            
            if question.lower() == 'quit':
                print("धन्यवाद! Thank you!")
                break
                
            if not question:
                continue
                
            print("🤔 Thinking...")
            
            try:
                response = model.generate_with_rag(
                    question,
                    tokenizer,
                    max_length=150,
                    temperature=0.8,
                    use_retrieval=True
                )
                
                print(f"💡 Answer: {response.generated_text}")
                
                if hasattr(response, 'generation_confidence'):
                    print(f"🎯 Confidence: {response.generation_confidence:.2f}")
                    
            except Exception as e:
                print(f"❌ Sorry, I couldn't process that: {e}")
                
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break

def main():
    """Main function with menu"""
    
    print("🕉️  Sanskrit LLM Usage Examples")
    print("=" * 40)
    
    if not os.path.exists("models/epoch_5.pt"):
        print("❌ Model not found! Please train the model first.")
        return
        
    print("Choose an example to run:")
    print("1. Question Answering")
    print("2. Text Analysis")
    print("3. Word Similarity")
    print("4. Model Interpretation")
    print("5. Simple Chat")
    print("6. Run All Examples")
    
    try:
        choice = input("\nEnter choice (1-6): ").strip()
        
        if choice == '1':
            example_question_answering()
        elif choice == '2':
            example_text_analysis()
        elif choice == '3':
            example_word_similarity()
        elif choice == '4':
            example_model_interpretation()
        elif choice == '5':
            simple_chat_example()
        elif choice == '6':
            example_question_answering()
            example_text_analysis()
            example_word_similarity()
            example_model_interpretation()
        else:
            print("Invalid choice!")
            
    except KeyboardInterrupt:
        print("\n\nExiting...")

if __name__ == "__main__":
    main()
