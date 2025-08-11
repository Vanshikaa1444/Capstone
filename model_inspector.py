"""
Model Inspector: Check what's actually in your trained model
"""

import torch
import os

def inspect_model_checkpoint():
    """Inspect the model checkpoint to understand its structure"""
    
    print("🔍 Inspecting Model Checkpoint")
    print("=" * 40)
    
    checkpoint_path = "models/epoch_5.pt"
    
    if not os.path.exists(checkpoint_path):
        print("❌ Model checkpoint not found!")
        return
        
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    print("✅ Checkpoint loaded successfully!")
    print(f"\nCheckpoint keys: {list(checkpoint.keys())}")
    
    # Inspect model state dict
    if 'model_state_dict' in checkpoint:
        model_state = checkpoint['model_state_dict']
        print(f"\n📊 Model State Dict:")
        print(f"   Number of parameters: {len(model_state)}")
        
        # Look for vocabulary-related parameters
        vocab_params = {}
        for key, param in model_state.items():
            if 'embedding' in key.lower() or 'output' in key.lower():
                vocab_params[key] = param.shape
                
        print(f"\n🔤 Vocabulary-related Parameters:")
        for key, shape in vocab_params.items():
            print(f"   {key}: {shape}")
            
        # Try to infer actual vocab size from embeddings
        embedding_shapes = [shape for key, shape in vocab_params.items() if 'embedding.weight' in key]
        if embedding_shapes:
            actual_vocab_size = embedding_shapes[0][0]
            print(f"\n✅ Inferred vocabulary size from embeddings: {actual_vocab_size}")
        else:
            print(f"\n❌ Could not determine vocabulary size")
            
    # Check RAG model state
    if 'rag_model_state_dict' in checkpoint:
        rag_state = checkpoint['rag_model_state_dict']
        print(f"\n📊 RAG Model State Dict:")
        print(f"   Number of parameters: {len(rag_state)}")
        
    # Check optimizer state
    if 'optimizer_state_dict' in checkpoint:
        print(f"\n📊 Optimizer state found")
        
    # Check epoch info
    if 'epoch' in checkpoint:
        print(f"\n📈 Training Info:")
        print(f"   Epoch: {checkpoint['epoch']}")
        
    if 'train_loss' in checkpoint:
        print(f"   Train Loss: {checkpoint['train_loss']:.4f}")
        
    if 'val_loss' in checkpoint:
        print(f"   Validation Loss: {checkpoint['val_loss']:.4f}")

def inspect_tokenizer():
    """Inspect the tokenizer"""
    
    print("\n🔤 Inspecting Tokenizer")
    print("=" * 40)
    
    tokenizer_path = "models/tokenizer.pkl"
    
    if not os.path.exists(tokenizer_path):
        print("❌ Tokenizer not found!")
        return
        
    # Load tokenizer
    import pickle
    with open(tokenizer_path, 'rb') as f:
        tokenizer_data = pickle.load(f)
        
    print("✅ Tokenizer loaded!")
    print(f"Type: {type(tokenizer_data)}")
    
    if hasattr(tokenizer_data, 'word_to_id'):
        vocab_size = len(tokenizer_data.word_to_id)
        print(f"Vocabulary size: {vocab_size}")
        print(f"First 10 words: {list(tokenizer_data.word_to_id.keys())[:10]}")
        print(f"Last 10 words: {list(tokenizer_data.word_to_id.keys())[-10:]}")
        
    if hasattr(tokenizer_data, 'special_tokens'):
        print(f"Special tokens: {tokenizer_data.special_tokens}")

def create_model_summary():
    """Create a summary of what we found"""
    
    print("\n📋 Model Summary")
    print("=" * 40)
    
    # Check file sizes
    files_to_check = [
        "models/epoch_5.pt",
        "models/tokenizer.pkl", 
        "models/word2vec.pkl"
    ]
    
    print("📁 File Information:")
    for file_path in files_to_check:
        if os.path.exists(file_path):
            size_mb = os.path.getsize(file_path) / (1024 * 1024)
            print(f"   ✅ {file_path}: {size_mb:.1f} MB")
        else:
            print(f"   ❌ {file_path}: Not found")
    
    # Try to load and inspect
    try:
        checkpoint = torch.load("models/epoch_5.pt", map_location='cpu', weights_only=False)
        
        # Get embedding layer info
        model_state = checkpoint['model_state_dict']
        
        # Find embedding shapes
        embedding_info = {}
        for key, param in model_state.items():
            if 'embedding' in key or 'output_projection' in key:
                embedding_info[key] = list(param.shape)
                
        print(f"\n🔧 Model Configuration Issues:")
        
        # Check for mismatches
        vocab_sizes = set()
        for key, shape in embedding_info.items():
            if len(shape) >= 2:
                vocab_sizes.add(shape[0])
                
        if len(vocab_sizes) > 1:
            print(f"   ❌ Inconsistent vocabulary sizes found: {vocab_sizes}")
        else:
            print(f"   ✅ Consistent vocabulary size: {list(vocab_sizes)[0] if vocab_sizes else 'Unknown'}")
            
        print(f"\n🔧 Embedding Layers:")
        for key, shape in embedding_info.items():
            print(f"   {key}: {shape}")
            
    except Exception as e:
        print(f"❌ Error inspecting model: {e}")

def main():
    inspect_model_checkpoint()
    inspect_tokenizer()
    create_model_summary()

if __name__ == "__main__":
    main()
