# Week 2: T5 Model Training (CLEANED VERSION)
# File: model_training.py
# Removed: BaselineQuestionGenerator (use pedagogical_alignment.py instead)

import torch
from transformers import (
    T5Tokenizer, T5ForConditionalGeneration,
    Trainer, TrainingArguments,
    DataCollatorForSeq2Seq
)
from torch.utils.data import Dataset
import json
import nltk
from nltk.tokenize import sent_tokenize
import os

class PatentQADataset(Dataset):
    """Dataset for training T5 on patent question generation"""
    
    def __init__(self, data_path, tokenizer, max_length=512, max_target_length=128):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_target_length = max_target_length
        
        # Prepare training examples
        self.examples = self._prepare_examples()
    
    def _prepare_examples(self):
        """Create training examples from dataset"""
        examples = []
        
        for item in self.data:
            text = item['text']
            
            # Generate questions from the text
            questions = self._generate_training_questions(text)
            
            for question in questions:
                # Input: "generate question: <context>"
                input_text = f"generate question: {text}"
                target_text = question
                
                examples.append({
                    'input_text': input_text,
                    'target_text': target_text
                })
        
        return examples
    
    def _generate_training_questions(self, text):
        """Generate training questions using various patterns"""
        questions = []
        sentences = sent_tokenize(text)
        
        if not sentences:
            return questions
        
        # Pattern 1: What questions
        for sentence in sentences[:2]:
            if len(sentence.split()) > 5:
                words = sentence.lower().split()
                content_words = [w for w in words if len(w) > 3 and w.isalpha()]
                
                if content_words:
                    questions.append(f"What is {content_words[0]}?")
                    if len(content_words) > 1:
                        questions.append(f"How does {content_words[1]} work?")
        
        # Pattern 2: Definition questions
        if "method" in text.lower() or "system" in text.lower():
            questions.append("What method is described?")
            questions.append("What is the purpose of this system?")
        
        # Pattern 3: Process questions
        if "process" in text.lower() or "step" in text.lower():
            questions.append("What are the main steps in this process?")
        
        return questions[:3]
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Tokenize input
        inputs = self.tokenizer(
            example['input_text'],
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors="pt"
        )
        
        # Tokenize target
        targets = self.tokenizer(
            example['target_text'],
            max_length=self.max_target_length,
            truncation=True,
            padding=False,
            return_tensors="pt"
        )
        
        return {
            'input_ids': inputs['input_ids'].squeeze(),
            'attention_mask': inputs['attention_mask'].squeeze(),
            'labels': targets['input_ids'].squeeze()
        }

class T5QuestionGenerator:
    """T5-based question generator"""
    
    def __init__(self, model_name='t5-small'):
        self.model_name = model_name
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
    
    def train(self, train_data_path, output_dir='./results', num_epochs=3):
        """Fine-tune T5 model"""
        print("Loading training data...")
        train_dataset = PatentQADataset(train_data_path, self.tokenizer)
        
        print(f"Training examples: {len(train_dataset)}")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=4,
            warmup_steps=100,
            weight_decay=0.01,
            logging_dir='./logs',
            logging_steps=10,
            save_steps=500,
            evaluation_strategy="no",
            save_strategy="epoch",
            load_best_model_at_end=False,
            dataloader_num_workers=0,
            fp16=torch.cuda.is_available(),
        )
        
        # Data collator
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=self.model,
            padding=True
        )
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator,
        )
        
        print("Starting training...")
        trainer.train()
        
        # Save the model
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)
        
        print(f"Model saved to {output_dir}")
        return output_dir
    
    def load_model(self, model_path):
        """Load fine-tuned model"""
        self.tokenizer = T5Tokenizer.from_pretrained(model_path)
        self.model = T5ForConditionalGeneration.from_pretrained(model_path)
        self.model.to(self.device)
        print(f"Model loaded from {model_path}")
    
    def generate_questions(self, text, num_questions=3):
        """Generate questions using fine-tuned T5"""
        questions = []
        
        for i in range(num_questions):
            input_text = f"generate question: {text}"
            
            inputs = self.tokenizer(
                input_text,
                max_length=512,
                truncation=True,
                padding=True,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=128,
                    num_beams=4,
                    temperature=0.7,
                    do_sample=True,
                    early_stopping=True,
                    pad_token_id=self.tokenizer.pad_token_id
                )
            
            question = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            questions.append({
                'question': question,
                'difficulty': 'Intermediate',
                'type': 't5-generated'
            })
        
        return questions

def train_t5_model(data_path):
    """Train T5 model on patent dataset"""
    
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}")
        print("Please run Week 1 first: python run_project.py --week 1")
        return None
    
    print("=== T5 Model Training ===")
    
    t5_generator = T5QuestionGenerator()
    
    print("\nTraining T5 model...")
    model_dir = t5_generator.train(data_path, num_epochs=2)
    
    # Test the model
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    if data:
        test_sample = data[0]
        print(f"\nTesting on sample text:")
        print(f"Text: {test_sample['text'][:200]}...")
        
        questions = t5_generator.generate_questions(test_sample['text'])
        print(f"\nGenerated questions:")
        for i, q in enumerate(questions, 1):
            print(f"{i}. {q['question']}")
    
    return t5_generator, model_dir

if __name__ == "__main__":
    data_path = "data/patent_dataset.json"
    
    if os.path.exists(data_path):
        t5_gen, model_path = train_t5_model(data_path)
        if t5_gen:
            print(f"\n✅ T5 model trained successfully!")
            print(f"Model saved to: {model_path}")
    else:
        print(f"Please run data collection first: python run_project.py --week 1")