# Week 1: Data Collection and Preprocessing (CLEANED VERSION)
# File: data_collection.py

import json
import os
import re
from datetime import datetime
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

def create_sample_dataset():
    """Create comprehensive sample dataset"""
    
    sample_patents = [
        {
            'patent_number': 'US10123456',
            'patent_title': 'Machine Learning System for Patent Analysis',
            'patent_abstract': '''A machine learning system for patent analysis comprises a neural network architecture designed to process and analyze patent documents automatically. The system includes natural language processing components that extract key technical features from patent texts. The neural network uses deep learning algorithms to improve classification accuracy over time. The system processes large datasets of patent documents and generates insights about technology trends and patent landscapes. Key components include text preprocessing modules, feature extraction algorithms, classification networks, and visualization tools for presenting analysis results.'''
        },
        {
            'patent_number': 'US10234567',
            'patent_title': 'Automated Control System for Manufacturing Processes',
            'patent_abstract': '''An automated control system for manufacturing processes includes sensors, actuators, and a central processing unit that monitors production parameters in real-time. The system uses feedback control loops to maintain optimal operating conditions and minimize defects in manufactured products. Advanced algorithms analyze sensor data to predict potential failures and automatically adjust machine settings. The control system integrates with existing manufacturing equipment and provides real-time monitoring capabilities. Safety mechanisms ensure proper operation and emergency shutdown procedures when abnormal conditions are detected.'''
        },
        {
            'patent_number': 'US10345678',
            'patent_title': 'Computer Vision System for Quality Inspection',
            'patent_abstract': '''A computer vision system for automated quality inspection utilizes advanced image processing algorithms to detect defects in manufactured products. The system includes high-resolution cameras, illumination systems, and image analysis software that can identify various types of defects. Machine learning models are trained on large datasets of product images to improve detection accuracy. The system provides real-time feedback to production lines and generates quality reports for manufacturing process optimization. Integration with existing production systems enables automated sorting and rejection of defective products.'''
        },
        {
            'patent_number': 'US10456789',
            'patent_title': 'Natural Language Processing for Document Analysis',
            'patent_abstract': '''A natural language processing system for document analysis employs advanced linguistic algorithms to extract meaningful information from unstructured text documents. The system includes tokenization, part-of-speech tagging, named entity recognition, and semantic analysis components. Deep learning models process document content to identify key concepts, relationships, and themes. The system supports multiple languages and document formats, providing automated summarization and classification capabilities. Applications include legal document analysis, scientific literature review, and business intelligence gathering from textual data sources.'''
        },
        {
            'patent_number': 'US10567890',
            'patent_title': 'Robotic Process Automation System',
            'patent_abstract': '''A robotic process automation system automates repetitive business processes using software robots that mimic human interactions with computer applications. The system includes workflow designers, execution engines, and monitoring tools that enable creation and management of automated processes. Artificial intelligence components allow robots to handle exceptions and adapt to changes in application interfaces. The system integrates with various enterprise applications and provides audit trails for compliance. User-friendly interfaces enable business users to create and modify automation workflows without programming expertise.'''
        }
    ]
    
    # Expand to 100 patents by creating variations
    expanded_patents = []
    for i in range(100):
        base_idx = i % len(sample_patents)
        patent = sample_patents[base_idx].copy()
        
        variation_num = i + 1
        patent['patent_number'] = f"US{10000000 + variation_num:08d}"
        
        # Modify abstract slightly for variety
        abstract = patent['patent_abstract']
        if i % 3 == 1:
            abstract = abstract.replace('system', 'platform').replace('includes', 'comprises')
        elif i % 3 == 2:
            abstract = abstract.replace('algorithm', 'method').replace('process', 'procedure')
        
        patent['patent_abstract'] = abstract
        expanded_patents.append(patent)
    
    return expanded_patents

def chunk_text(text, max_words=150):
    """Chunk text into manageable pieces"""
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = []
    current_words = 0
    
    for sentence in sentences:
        words_in_sentence = len(word_tokenize(sentence))
        
        if current_words + words_in_sentence <= max_words:
            current_chunk.append(sentence)
            current_words += words_in_sentence
        else:
            if current_chunk:
                chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
            current_words = words_in_sentence
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks

def generate_seed_questions(text):
    """Generate basic seed questions for a text chunk"""
    questions = []
    
    templates = [
        ("What is the main purpose of this system?", "Beginner"),
        ("How does this technology work?", "Intermediate"),
        ("What are the key components described?", "Beginner"),
        ("What problem does this system solve?", "Intermediate"),
        ("What are the advantages of this approach?", "Advanced"),
    ]
    
    for question_text, difficulty in templates:
        questions.append({
            'question': question_text,
            'answer_span': text[:100] + "...",
            'difficulty': difficulty,
            'type': 'seed'
        })
    
    return questions

def create_complete_dataset():
    """Create the complete dataset"""
    
    print("🔧 Creating dataset...")
    
    # Create directories
    os.makedirs('data', exist_ok=True)
    
    # Get sample patents
    patents = create_sample_dataset()
    print(f"✅ Created {len(patents)} patent samples")
    
    # Process into chunks
    dataset = []
    for patent in patents:
        patent_id = patent['patent_number']
        title = patent['patent_title']
        abstract = patent['patent_abstract']
        
        # Create chunks
        chunks = chunk_text(abstract)
        
        for j, chunk in enumerate(chunks):
            if len(chunk.split()) >= 20:  # Only substantial chunks
                # Generate seed questions
                questions = generate_seed_questions(chunk)
                
                dataset.append({
                    'patent_id': patent_id,
                    'title': title,
                    'chunk_id': f"{patent_id}_chunk_{j}",
                    'text': chunk,
                    'word_count': len(chunk.split()),
                    'seed_questions': questions
                })
    
    print(f"✅ Created {len(dataset)} text chunks")
    
    # Count total questions
    total_questions = sum(len(item['seed_questions']) for item in dataset)
    print(f"✅ Generated {total_questions} seed questions")
    
    # Save main dataset
    with open('data/patent_dataset.json', 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    print("✅ Saved: data/patent_dataset.json")
    
    # Create gold set (first 50 items)
    gold_set = dataset[:50]
    with open('data/gold_set.json', 'w', encoding='utf-8') as f:
        json.dump(gold_set, f, indent=2, ensure_ascii=False)
    print("✅ Saved: data/gold_set.json")
    
    print(f"\n📊 DATASET SUMMARY:")
    print(f"Patents: {len(patents)}")
    print(f"Text chunks: {len(dataset)}")
    print(f"Total questions: {total_questions}")
    print(f"Avg questions per chunk: {total_questions/len(dataset):.1f}")
    
    print(f"\n🎉 WEEK 1 DATA COLLECTION COMPLETED!")
    return True

if __name__ == "__main__":
    success = create_complete_dataset()
    if success:
        print("✅ Ready for Week 2: python run_project.py --week 2")