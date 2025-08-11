"""
Quick Fix for Text Generation
This script implements proper text generation for your current model
"""

import os
import sys
import torch
import torch.nn.functional as F

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '.'))

from config.model_config import SanskritLLMConfig
from src.tokenizer.sanskrit_tokenizer import SanskritTokenizer
from src.models.sanskrit_llm import SanskritLLM

class TextGenerator:
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
    def generate_text(self, prompt, max_length=50, temperature=0.8, top_k=10):
        """Generate text using the current model with proper decoding strategy"""
        
        print(f"🎯 Generating text for: '{prompt}'")
        
        # Encode the prompt
        input_tokens = self.tokenizer.encode(prompt, max_length=50)
        
        # Remove padding and get actual tokens
        actual_tokens = []
        for token in input_tokens:
            if token == self.tokenizer.word_to_id.get('[PAD]', 0):
                break
            actual_tokens.append(token)
        
        print(f"📝 Input tokens: {actual_tokens}")
        
        # Convert to tensor
        input_ids = torch.tensor([actual_tokens], device=self.device)
        
        # Generated tokens
        generated_tokens = actual_tokens.copy()
        
        # Set model to eval mode
        self.model.eval()
        
        with torch.no_grad():
            for step in range(max_length):
                print(f"   Step {step+1}: ", end="")
                
                # Current input
                current_input = torch.tensor([generated_tokens], device=self.device)
                
                try:
                    # Get model output
                    outputs = self.model(current_input)
                    
                    # Extract logits
                    if 'logits' in outputs:
                        logits = outputs['logits']
                    elif 'encoder_output' in outputs:
                        # If only encoder output, we need to add a simple head
                        encoder_out = outputs['encoder_output']
                        # Use a simple linear projection
                        logits = torch.matmul(encoder_out, self.model.get_embeddings().weight.t())
                    else:
                        print("No usable output found")
                        break
                    
                    # Get logits for the last token
                    next_token_logits = logits[0, -1, :]
                    
                    # Apply temperature
                    if temperature > 0:
                        next_token_logits = next_token_logits / temperature
                    
                    # Apply top-k filtering
                    if top_k > 0:
                        top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                        # Set all other logits to -inf
                        filtered_logits = torch.full_like(next_token_logits, float('-inf'))
                        filtered_logits[top_k_indices] = top_k_logits
                        next_token_logits = filtered_logits
                    
                    # Convert to probabilities
                    probs = F.softmax(next_token_logits, dim=-1)
                    
                    # Sample next token
                    if temperature > 0:
                        next_token = torch.multinomial(probs, 1).item()
                    else:
                        next_token = torch.argmax(probs).item()
                    
                    # Check for end conditions
                    if next_token == self.tokenizer.word_to_id.get('[EOS]', -1):
                        print("EOS")
                        break
                    
                    if next_token == self.tokenizer.word_to_id.get('[PAD]', 0):
                        print("PAD")
                        break
                    
                    # Add to generated sequence
                    generated_tokens.append(next_token)
                    
                    # Decode and show progress
                    if next_token in self.tokenizer.id_to_word:
                        word = self.tokenizer.id_to_word[next_token]
                        print(f"'{word}' (ID: {next_token})")
                    else:
                        print(f"UNK (ID: {next_token})")
                    
                    # Limit sequence length to prevent memory issues
                    if len(generated_tokens) > 100:
                        print("   Max length reached")
                        break
                        
                except Exception as e:
                    print(f"Error at step {step+1}: {e}")
                    break
        
        # Decode the full generated sequence
        try:
            generated_text = self.tokenizer.decode(generated_tokens)
            
            # Clean up the output
            generated_text = generated_text.replace('[BOS]', '').replace('[EOS]', '').strip()
            
            return generated_text
            
        except Exception as e:
            print(f"❌ Decoding error: {e}")
            return ""

def test_text_generation():
    """Test text generation with current model"""
    
    print("🚀 Testing Text Generation Fix")
    print("=" * 40)
    
    # Check if model exists
    model_path = "models/epoch_5.pt"
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("Please train the model first!")
        return
    
    # Load tokenizer
    print("📚 Loading tokenizer...")
    tokenizer = SanskritTokenizer()
    tokenizer.load("models/tokenizer.pkl")
    actual_vocab_size = len(tokenizer.word_to_id)
    print(f"✅ Tokenizer loaded (vocab: {actual_vocab_size})")
    
    # Load model with correct config
    print("🧠 Loading model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Create config with correct vocab size
    config = SanskritLLMConfig()
    config.VOCAB_SIZE = actual_vocab_size
    
    # Initialize model
    model = SanskritLLM(config).to(device)
    
    # Load with vocab fix
    model_state_dict = checkpoint['model_state_dict']
    fixed_state_dict = {}
    
    for key, param in model_state_dict.items():
        if key in ['output_projection.weight', 'output_projection.bias']:
            if key == 'output_projection.weight':
                fixed_param = param[:actual_vocab_size, :]
            elif key == 'output_projection.bias':
                fixed_param = param[:actual_vocab_size]
            fixed_state_dict[key] = fixed_param
        else:
            fixed_state_dict[key] = param
    
    model.load_state_dict(fixed_state_dict)
    model.eval()
    print(f"✅ Model loaded on {device}")
    
    # Create text generator
    generator = TextGenerator(model, tokenizer, device)
    
    # Test prompts
    test_prompts = [
        "What is dharma",
        "yoga",
        "Sanskrit",
        "meditation",
        "karma"
    ]
    
    print(f"\n🎯 Testing Text Generation")
    print("=" * 30)
    
    for i, prompt in enumerate(test_prompts):
        print(f"\n📝 Test {i+1}: '{prompt}'")
        print("-" * 20)
        
        try:
            generated_text = generator.generate_text(
                prompt, 
                max_length=20, 
                temperature=0.8, 
                top_k=5
            )
            
            print(f"✨ Generated: '{generated_text}'")
            
            if generated_text and len(generated_text.strip()) > 0:
                print("✅ Generation successful!")
            else:
                print("⚠️  Empty generation (normal for small model)")
                
        except Exception as e:
            print(f"❌ Generation error: {e}")
    
    # Interactive generation
    print(f"\n🎮 Interactive Generation Test")
    print("Type a prompt or 'quit' to exit:")
    
    while True:
        try:
            user_prompt = input("\n🔤 Prompt: ").strip()
            
            if user_prompt.lower() in ['quit', 'exit', '']:
                break
            
            print("🤔 Generating...")
            generated = generator.generate_text(
                user_prompt,
                max_length=30,
                temperature=0.8,
                top_k=10
            )
            
            print(f"✨ Result: '{generated}'")
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\n🙏 Thank you for testing!")

def quick_model_analysis():
    """Quick analysis of why generation might not work"""
    
    print("\n🔍 Quick Model Analysis")
    print("=" * 30)
    
    try:
        # Load components
        tokenizer = SanskritTokenizer()
        tokenizer.load("models/tokenizer.pkl")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load("models/epoch_5.pt", map_location=device, weights_only=False)
        
        config = SanskritLLMConfig()
        config.VOCAB_SIZE = len(tokenizer.word_to_id)
        
        model = SanskritLLM(config).to(device)
        
        # Quick test
        test_input = "What is dharma"
        tokens = tokenizer.encode(test_input, max_length=20)
        input_tensor = torch.tensor([tokens], device=device)
        
        print(f"Input: '{test_input}'")
        print(f"Tokens: {tokens}")
        print(f"Vocabulary size: {len(tokenizer.word_to_id)}")
        
        with torch.no_grad():
            model.eval()
            output = model(input_tensor)
            print(f"Model output keys: {list(output.keys())}")
            
            if 'logits' in output:
                logits = output['logits']
                print(f"Logits shape: {logits.shape}")
                
                # Check if logits make sense
                probs = torch.softmax(logits[0, -1], dim=-1)
                top_probs, top_indices = torch.topk(probs, 5)
                
                print("Top 5 next word predictions:")
                for i in range(5):
                    token_id = top_indices[i].item()
                    prob = top_probs[i].item()
                    word = tokenizer.id_to_word.get(token_id, f"<ID:{token_id}>")
                    print(f"  {word}: {prob:.3f}")
                
                print("✅ Model can predict next words!")
            else:
                print("❌ No logits found - this is the problem!")
                print("Available outputs:", list(output.keys()))
    
    except Exception as e:
        print(f"❌ Analysis error: {e}")

def main():
    """Main function"""
    
    print("🔧 Sanskrit LLM - Text Generation Fix")
    print("=" * 50)
    
    # Run analysis first
    quick_model_analysis()
    
    # Test generation
    test_text_generation()
    
    print(f"\n💡 If generation is still limited:")
    print("1. The 32-token vocabulary is very small")
    print("2. Training data (20 QA pairs) is insufficient")
    print("3. Run collect_enhanced_data.py for more data")
    print("4. Run build_enhanced_tokenizer.py for larger vocabulary")
    print("5. Re-train with enhanced dataset")

if __name__ == "__main__":
    main()
