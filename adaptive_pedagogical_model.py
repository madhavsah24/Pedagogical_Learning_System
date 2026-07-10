# Week 2: Adaptive Pedagogical Model (CLEANED VERSION)
# File: adaptive_pedagogical_model.py
# Removed: AdaptiveTemplateGenerator, CognitiveLevelMapper (redundant)
# Kept: TextComplexityAnalyzer (unique), NovelAdaptivePedagogicalModel (core)

import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import numpy as np
from typing import Dict
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

class TextComplexityAnalyzer:
    """Analyze text complexity for adaptive question generation"""
    
    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            nltk.download('stopwords')
            self.stop_words = set(stopwords.words('english'))
    
    def calculate_complexity_score(self, text: str) -> float:
        """
        Calculate multidimensional complexity score
        Returns: 0.0 (simple) to 1.0 (complex)
        """
        sentences = sent_tokenize(text)
        words = word_tokenize(text.lower())
        
        metrics = {
            'lexical_diversity': self._lexical_diversity(words),
            'sentence_length': self._avg_sentence_length(sentences, words),
            'technical_density': self._technical_term_density(text),
            'syntactic_complexity': self._syntactic_complexity(sentences)
        }
        
        # Weighted average
        complexity = (
            0.25 * metrics['lexical_diversity'] +
            0.25 * metrics['sentence_length'] +
            0.25 * metrics['technical_density'] +
            0.25 * metrics['syntactic_complexity']
        )
        
        return np.clip(complexity, 0.0, 1.0)
    
    def _lexical_diversity(self, words: list) -> float:
        """Calculate type-token ratio (lexical diversity)"""
        if not words:
            return 0.0
        content_words = [w for w in words if w.isalpha() and w not in self.stop_words]
        if not content_words:
            return 0.0
        return min(len(set(content_words)) / len(content_words), 1.0)
    
    def _avg_sentence_length(self, sentences: list, words: list) -> float:
        """Calculate normalized average sentence length"""
        if not sentences:
            return 0.0
        avg_length = len(words) / len(sentences)
        # Normalize: very short (< 10 words) = 0.0, long (> 30 words) = 1.0
        return np.clip((avg_length - 10) / 20, 0.0, 1.0)
    
    def _technical_term_density(self, text: str) -> float:
        """Measure density of technical/domain-specific terms"""
        patent_terms = [
            'system', 'method', 'apparatus', 'algorithm', 'network',
            'process', 'device', 'invention', 'claims', 'specification',
            'prior art', 'novel', 'non-obvious', 'utility', 'patent'
        ]
        
        text_lower = text.lower()
        term_count = sum(1 for term in patent_terms if term in text_lower)
        
        # Normalize to 0-1 scale
        return min(term_count / 5, 1.0)
    
    def _syntactic_complexity(self, sentences: list) -> float:
        """Estimate syntactic complexity through clause counting"""
        if not sentences:
            return 0.0
        
        clause_indicators = ['which', 'that', 'because', 'although', 'since', 'when']
        avg_clauses = 0
        
        for sentence in sentences:
            clause_count = sum(1 for indicator in clause_indicators 
                             if indicator in sentence.lower())
            avg_clauses += clause_count
        
        avg_clauses = avg_clauses / len(sentences) if sentences else 0
        return min(avg_clauses / 3, 1.0)

class NovelAdaptivePedagogicalModel(torch.nn.Module):
    """
    Novel adaptive pedagogical model combining:
    1. T5 for base question generation
    2. Learner profile adaptation
    3. Complexity-aware question morphing
    """
    
    def __init__(self, model_name: str = 't5-small'):
        super().__init__()
        
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.t5_model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.t5_model.to(self.device)
        
        # Novel components
        self.complexity_analyzer = TextComplexityAnalyzer()
        
        # Adaptive parameters
        self.learner_embedding_dim = 64
        self.learner_embedding = torch.nn.Embedding(1000, self.learner_embedding_dim)
    
    def forward(self, text: str, learner_id: int, learner_profile: Dict = None):
        """Forward pass with learner adaptation"""
        
        # Get text complexity
        complexity = self.complexity_analyzer.calculate_complexity_score(text)
        
        # Determine appropriate difficulty
        if learner_profile:
            current_level = learner_profile.get('current_level', 'Intermediate')
        else:
            current_level = 'Intermediate'
        
        # Generate T5 input
        input_text = f"generate adaptive question: {text}"
        inputs = self.tokenizer(
            input_text,
            max_length=512,
            truncation=True,
            padding=True,
            return_tensors="pt"
        ).to(self.device)
        
        # Generate with T5
        with torch.no_grad():
            outputs = self.t5_model.generate(
                **inputs,
                max_length=128,
                num_beams=4,
                temperature=0.7,
                early_stopping=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        generated_question = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Post-process based on learner profile
        adapted_question = self._adapt_question(
            generated_question, current_level, complexity
        )
        
        return adapted_question
    
    def _adapt_question(self, question: str, learner_level: str, 
                       complexity: float) -> str:
        """Adapt question based on learner level and text complexity"""
        
        # Simplify or complexify question based on learner level
        if learner_level == 'Beginner' and complexity > 0.7:
            # Simplify complex questions for beginners
            question = self._simplify_question(question)
        elif learner_level == 'Advanced' and complexity < 0.4:
            # Add complexity for advanced learners
            question = self._complexify_question(question)
        
        return question
    
    def _simplify_question(self, question: str) -> str:
        """Simplify a complex question"""
        import re
        
        # Remove subordinate clauses
        question = re.sub(r',\s*which.*?\?', '?', question)
        question = re.sub(r'that\s+\w+\s+', '', question)
        
        # Use simpler vocabulary
        simplifications = {
            'utilize': 'use',
            'implements': 'uses',
            'comprises': 'includes',
            'mechanism': 'method'
        }
        
        for complex_word, simple_word in simplifications.items():
            question = question.replace(complex_word, simple_word)
        
        return question
    
    def _complexify_question(self, question: str) -> str:
        """Add complexity to a simple question"""
        
        # Add conditional clauses
        if not any(word in question for word in ['compare', 'contrast', 'evaluate']):
            if '?' in question:
                question = question.replace('?', ' compared to existing methods?')
        
        return question

# Example usage
if __name__ == "__main__":
    print("Initializing Adaptive Pedagogical Model...")
    
    model = NovelAdaptivePedagogicalModel()
    
    sample_text = """
    A machine learning system for patent analysis uses neural networks 
    to process documents automatically. The system includes NLP components.
    """
    
    learner_profile = {'current_level': 'Intermediate'}
    
    question = model(sample_text, learner_id=1, learner_profile=learner_profile)
    print(f"Generated question: {question}")
    
    # Test complexity analyzer
    analyzer = TextComplexityAnalyzer()
    complexity = analyzer.calculate_complexity_score(sample_text)
    print(f"Text complexity: {complexity:.2f}")