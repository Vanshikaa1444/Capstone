"""
Sanskrit Data Collector - Phase 1 Implementation
Collect more Sanskrit texts and generate QA pairs to improve the model
"""

import os
import json
import requests
import re
from collections import Counter
from urllib.parse import urlparse

class SanskritDataCollector:
    def __init__(self):
        self.texts = []
        self.qa_pairs = []
        
    def collect_local_sanskrit_texts(self):
        """Collect Sanskrit texts from local directories"""
        print("🔍 Scanning local Sanskrit files...")
        
        local_texts = []
        
        # Check sanskrit directory
        sanskrit_dirs = [
            "sanskrit/texts",
            "sanskrit/translations", 
            "sanskrit/dcs/data"
        ]
        
        for dir_path in sanskrit_dirs:
            if os.path.exists(dir_path):
                print(f"📁 Checking {dir_path}...")
                for root, dirs, files in os.walk(dir_path):
                    for file in files:
                        if file.endswith(('.txt', '.md')):
                            file_path = os.path.join(root, file)
                            try:
                                with open(file_path, 'r', encoding='utf-8') as f:
                                    content = f.read()
                                    if len(content) > 100:  # Only meaningful texts
                                        local_texts.append({
                                            'source': file,
                                            'content': content[:5000]  # Limit size
                                        })
                                        print(f"   ✅ {file}: {len(content)} chars")
                            except Exception as e:
                                print(f"   ❌ {file}: {e}")
        
        return local_texts
    
    def download_online_texts(self):
        """Download Sanskrit texts from online sources"""
        print("\n🌐 Downloading online Sanskrit texts...")
        
        online_texts = []
        
        # Public domain Sanskrit texts
        sources = [
            {
                'name': 'Bhagavad Gita (Simple)',
                'url': 'https://raw.githubusercontent.com/gita/bhagavad-gita-api/main/src/data/en/verses.json',
                'type': 'json'
            }
        ]
        
        for source in sources:
            try:
                print(f"📥 Downloading {source['name']}...")
                response = requests.get(source['url'], timeout=10)
                
                if response.status_code == 200:
                    if source['type'] == 'json':
                        data = response.json()
                        # Extract text from JSON structure
                        text_content = self.extract_text_from_gita_json(data)
                    else:
                        text_content = response.text
                    
                    online_texts.append({
                        'source': source['name'],
                        'content': text_content
                    })
                    print(f"   ✅ Downloaded: {len(text_content)} chars")
                else:
                    print(f"   ❌ Failed: HTTP {response.status_code}")
                    
            except Exception as e:
                print(f"   ❌ Error downloading {source['name']}: {e}")
        
        return online_texts
    
    def extract_text_from_gita_json(self, gita_data):
        """Extract meaningful text from Bhagavad Gita JSON"""
        extracted_text = []
        
        try:
            # Structure varies, try different approaches
            if isinstance(gita_data, list):
                for verse in gita_data[:50]:  # Limit verses
                    if isinstance(verse, dict):
                        # Try different field names
                        for field in ['text', 'sanskrit', 'translation', 'meaning', 'verse']:
                            if field in verse and verse[field]:
                                extracted_text.append(str(verse[field]))
            
            elif isinstance(gita_data, dict):
                # If it's a nested structure
                for key, value in gita_data.items():
                    if isinstance(value, list):
                        for item in value[:20]:  # Limit items
                            if isinstance(item, dict):
                                for field in ['text', 'sanskrit', 'translation']:
                                    if field in item and item[field]:
                                        extracted_text.append(str(item[field]))
        
        except Exception as e:
            print(f"   ⚠️  JSON parsing error: {e}")
        
        return '\n'.join(extracted_text) if extracted_text else "Sample Sanskrit text from Bhagavad Gita"
    
    def create_sample_sanskrit_texts(self):
        """Create sample Sanskrit texts if downloads fail"""
        print("\n📝 Creating sample Sanskrit texts...")
        
        sample_texts = [
            {
                'source': 'Dharma Concepts',
                'content': '''
                धर्मो रक्षति रक्षितः। 
                Dharma protects those who protect dharma.
                Dharma is the foundation of righteous living.
                What is dharma? Dharma refers to righteous duty, moral law, and natural order.
                Dharma guides individuals toward ethical conduct and spiritual growth.
                '''
            },
            {
                'source': 'Yoga Philosophy', 
                'content': '''
                योगः कर्मसु कौशलम्।
                Yoga is skill in action.
                What is yoga? Yoga means union - the connection of individual consciousness with universal consciousness.
                Yoga practice includes physical postures, breathing techniques, and meditation.
                The goal of yoga is self-realization and liberation from suffering.
                '''
            },
            {
                'source': 'Karma Understanding',
                'content': '''
                कर्मण्येवाधिकारस्ते मा फलेषु कदाचन।
                You have a right to action, but never to the fruits of action.
                What is karma? Karma is the law of cause and effect governing all actions.
                Every action produces consequences that affect our future experiences.
                Understanding karma helps us act with wisdom and detachment.
                '''
            },
            {
                'source': 'Sanskrit Literature',
                'content': '''
                Sanskrit is the ancient language of India and Hindu scriptures.
                What is Sanskrit literature? Sanskrit literature includes the Vedas, Upanishads, epics like Ramayana and Mahabharata.
                Sanskrit poetry explores themes of love, devotion, philosophy, and spiritual wisdom.
                Great Sanskrit authors include Kalidasa, Bhartrhari, and many others.
                '''
            },
            {
                'source': 'Vedic Wisdom',
                'content': '''
                सत्यमेव जयते।
                Truth alone triumphs.
                What are the Vedas? The Vedas are the oldest Sanskrit scriptures containing hymns, rituals, and philosophy.
                Vedic wisdom teaches about the nature of reality, consciousness, and spiritual liberation.
                The Upanishads, part of Vedic literature, explore the deepest philosophical questions.
                '''
            }
        ]
        
        return sample_texts
    
    def clean_and_process_text(self, text):
        """Clean and normalize text for better processing"""
        if not text:
            return ""
        
        # Basic cleaning
        text = text.strip()
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special formatting characters
        text = re.sub(r'[^\u0900-\u097F\u0020-\u007E\u00A0-\u00FF\n]', '', text)
        
        # Ensure sentences end properly
        text = re.sub(r'([.!?])\s*', r'\1 ', text)
        
        return text.strip()
    
    def generate_qa_pairs_from_text(self, text, source_name):
        """Generate question-answer pairs from text"""
        qa_pairs = []
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        
        for sentence in sentences[:3]:  # Limit per text
            words = sentence.split()
            if len(words) < 3:
                continue
                
            # Generate different question types
            
            # 1. "What is X?" questions
            for word in words:
                if len(word) > 4 and word.lower() not in ['what', 'this', 'that', 'with', 'from', 'they', 'have', 'will']:
                    question = f"What is {word}?"
                    qa_pairs.append({
                        'question': question,
                        'answer': sentence,
                        'source': source_name,
                        'type': 'definition'
                    })
                    break  # One per sentence
            
            # 2. "Tell me about X" questions
            if len(words) > 2:
                key_word = words[0] if len(words[0]) > 3 else words[1] if len(words) > 1 else words[0]
                question = f"Tell me about {key_word}."
                qa_pairs.append({
                    'question': question,
                    'answer': sentence,
                    'source': source_name,
                    'type': 'explanation'
                })
            
            # 3. "Explain X" questions
            if 'dharma' in sentence.lower() or 'yoga' in sentence.lower() or 'karma' in sentence.lower():
                concept = None
                if 'dharma' in sentence.lower():
                    concept = 'dharma'
                elif 'yoga' in sentence.lower():
                    concept = 'yoga'
                elif 'karma' in sentence.lower():
                    concept = 'karma'
                
                if concept:
                    question = f"Explain {concept}."
                    qa_pairs.append({
                        'question': question,
                        'answer': sentence,
                        'source': source_name,
                        'type': 'concept'
                    })
        
        return qa_pairs[:5]  # Limit QA pairs per text
    
    def collect_all_data(self):
        """Main function to collect all Sanskrit data"""
        print("🕉️  Sanskrit Data Collection Started")
        print("=" * 50)
        
        all_texts = []
        all_qa_pairs = []
        
        # 1. Collect local texts
        local_texts = self.collect_local_sanskrit_texts()
        all_texts.extend(local_texts)
        print(f"✅ Local texts: {len(local_texts)}")
        
        # 2. Download online texts
        online_texts = self.download_online_texts()
        all_texts.extend(online_texts)
        print(f"✅ Online texts: {len(online_texts)}")
        
        # 3. Add sample texts
        sample_texts = self.create_sample_sanskrit_texts()
        all_texts.extend(sample_texts)
        print(f"✅ Sample texts: {len(sample_texts)}")
        
        # 4. Process all texts and generate QA pairs
        print(f"\n📝 Processing {len(all_texts)} texts...")
        
        for i, text_data in enumerate(all_texts):
            print(f"Processing {i+1}/{len(all_texts)}: {text_data['source']}")
            
            # Clean text
            cleaned_content = self.clean_and_process_text(text_data['content'])
            
            # Generate QA pairs
            qa_pairs = self.generate_qa_pairs_from_text(cleaned_content, text_data['source'])
            all_qa_pairs.extend(qa_pairs)
            
            print(f"   Generated {len(qa_pairs)} QA pairs")
        
        # 5. Save collected data
        print(f"\n💾 Saving collected data...")
        
        # Create enhanced data directory
        os.makedirs("data/enhanced", exist_ok=True)
        
        # Save all texts
        with open("data/enhanced/collected_texts.json", 'w', encoding='utf-8') as f:
            json.dump(all_texts, f, ensure_ascii=False, indent=2)
        
        # Save QA pairs
        with open("data/enhanced/enhanced_qa_pairs.json", 'w', encoding='utf-8') as f:
            json.dump(all_qa_pairs, f, ensure_ascii=False, indent=2)
        
        # Create vocabulary preview
        vocabulary_preview = self.create_vocabulary_preview(all_texts + [{'content': qa['question'] + ' ' + qa['answer']} for qa in all_qa_pairs])
        
        with open("data/enhanced/vocabulary_preview.json", 'w', encoding='utf-8') as f:
            json.dump(vocabulary_preview, f, ensure_ascii=False, indent=2)
        
        # Summary
        print(f"\n✨ Data Collection Summary")
        print("=" * 30)
        print(f"📚 Total texts: {len(all_texts)}")
        print(f"❓ Total QA pairs: {len(all_qa_pairs)}")
        print(f"📝 Estimated vocabulary: {len(vocabulary_preview['words'])} words")
        print(f"💾 Data saved to: data/enhanced/")
        
        return all_texts, all_qa_pairs
    
    def create_vocabulary_preview(self, texts):
        """Create a preview of vocabulary from collected texts"""
        word_freq = Counter()
        
        for text_data in texts:
            content = text_data.get('content', '')
            
            # Simple word extraction
            words = re.findall(r'\b\w+\b', content.lower())
            word_freq.update(words)
        
        # Get most common words
        most_common = word_freq.most_common(100)
        
        return {
            'total_words': len(word_freq),
            'total_tokens': sum(word_freq.values()),
            'words': most_common
        }

def main():
    """Main execution function"""
    
    print("🚀 Starting Enhanced Sanskrit Data Collection")
    print("This will collect more texts and generate QA pairs for better training")
    print()
    
    collector = SanskritDataCollector()
    
    try:
        texts, qa_pairs = collector.collect_all_data()
        
        print(f"\n🎉 Success! Collected:")
        print(f"   📖 {len(texts)} texts")
        print(f"   ❓ {len(qa_pairs)} QA pairs")
        print(f"\n📁 Files created:")
        print(f"   data/enhanced/collected_texts.json")
        print(f"   data/enhanced/enhanced_qa_pairs.json")
        print(f"   data/enhanced/vocabulary_preview.json")
        
        print(f"\n🔥 Next steps:")
        print(f"   1. Run: python build_enhanced_tokenizer.py")
        print(f"   2. Run: python train_enhanced_model.py")
        print(f"   3. Test with: python test_enhanced_model.py")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during data collection: {e}")
        return False

if __name__ == "__main__":
    main()
