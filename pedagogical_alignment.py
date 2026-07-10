# Week 3: Pedagogical Alignment and MCQ Generation (CLEANED VERSION)
# File: pedagogical_alignment.py
# This is now the PRIMARY question generation engine

import json
import random
import re
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
import os

class DifficultyClassifier:
    """Classify and generate questions by difficulty level"""
    
    def __init__(self):
        self.difficulty_keywords = {
            'Beginner': [
                'what is', 'define', 'list', 'identify', 'name', 'basic', 
                'simple', 'introduction', 'overview', 'purpose'
            ],
            'Intermediate': [
                'how does', 'explain', 'compare', 'analyze', 'describe',
                'process', 'method', 'implementation', 'application'
            ],
            'Advanced': [
                'why', 'evaluate', 'synthesize', 'optimize', 'design',
                'complex', 'advanced', 'architecture', 'algorithm', 'theory'
            ]
        }
        
        self.difficulty_templates = {
            'Beginner': [
                "What is {entity}?",
                "Define {entity}.",
                "List the main components of {entity}.",
                "What is the purpose of {entity}?",
                "Identify the key features of {entity}."
            ],
            'Intermediate': [
                "How does {entity} work?",
                "Explain the process of {entity}.",
                "Compare {entity} with traditional methods.",
                "Describe the implementation of {entity}.",
                "What are the steps involved in {entity}?"
            ],
            'Advanced': [
                "Why is {entity} more effective than alternatives?",
                "Evaluate the performance of {entity}.",
                "How would you optimize {entity}?",
                "Design an improved version of {entity}.",
                "Analyze the computational complexity of {entity}."
            ]
        }
    
    def classify_difficulty(self, question):
        """Classify question difficulty based on keywords"""
        question_lower = question.lower()
        scores = {}
        
        for difficulty, keywords in self.difficulty_keywords.items():
            score = sum(1 for keyword in keywords if keyword in question_lower)
            scores[difficulty] = score
        
        return max(scores.keys(), key=lambda k: scores[k]) if max(scores.values()) > 0 else 'Intermediate'
    
    def generate_difficulty_aware_questions(self, text, target_difficulty='Intermediate', num_questions=3):
        """Generate questions for specific difficulty level"""
        questions = []
        entities = self._extract_entities(text)
        
        if not entities:
            entities = ['the system', 'the method', 'the process']
        
        templates = self.difficulty_templates.get(target_difficulty, self.difficulty_templates['Intermediate'])
        selected_templates = random.sample(templates, min(num_questions, len(templates)))
        
        for template in selected_templates:
            entity = random.choice(entities)
            question = template.format(entity=entity.lower())
            
            questions.append({
                'question': question,
                'difficulty': target_difficulty,
                'type': 'difficulty-aware',
                'entity': entity
            })
        
        return questions
    
    def _extract_entities(self, text):
        """Extract entities from text for question generation"""
        try:
            words = word_tokenize(text.lower())
            stop_words = set(stopwords.words('english'))
        except:
            nltk.download('punkt')
            nltk.download('stopwords')
            words = word_tokenize(text.lower())
            stop_words = set(stopwords.words('english'))
        
        entities = []
        
        # Look for capitalized terms in original text
        capitalized = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
        entities.extend(capitalized)
        
        # Common technical terms
        tech_terms = ['algorithm', 'system', 'method', 'process', 'model', 'network', 'data', 'analysis']
        for term in tech_terms:
            if term in text.lower():
                entities.append(term)
        
        return list(set(entities))[:5]

class MCQGenerator:
    """Generate Multiple Choice Questions with distractors"""
    
    def __init__(self):
        # Load sentence transformer for semantic similarity
        try:
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        except:
            print("Warning: Could not load SentenceTransformer. MCQ generation may be limited.")
            self.sentence_model = None
    
    def generate_mcq(self, question, context, correct_answer=None):
        """Generate MCQ with distractors"""
        if not correct_answer:
            correct_answer = self._extract_answer(question, context)
        
        distractors = self._generate_distractors(correct_answer, context, question)
        
        # Combine correct answer with distractors
        all_options = [correct_answer] + distractors
        random.shuffle(all_options)
        
        # Find correct answer index
        correct_index = all_options.index(correct_answer)
        
        return {
            'question': question,
            'options': all_options,
            'correct_answer_index': correct_index,
            'correct_answer': correct_answer,
            'type': 'multiple_choice'
        }
    
    def _extract_answer(self, question, context):
        """Extract potential answer from context"""
        sentences = sent_tokenize(context)
        
        if sentences:
            # For "What is X?" questions, look for definitions
            if question.lower().startswith('what is'):
                for sentence in sentences:
                    if any(word in sentence.lower() for word in ['is', 'are', 'refers to', 'defined as']):
                        return sentence.strip()
            
            # Return first substantial sentence
            return sentences[0].strip()
        
        return "The answer can be found in the provided context."
    
    def _generate_distractors(self, correct_answer, context, question, num_distractors=3):
        """Generate plausible but incorrect answer options"""
        distractors = []
        
        # Method 1: Use similar sentences from context
        sentences = sent_tokenize(context)
        
        if self.sentence_model and len(sentences) > 1:
            # Use semantic similarity to find related but different sentences
            correct_embedding = self.sentence_model.encode([correct_answer])
            sentence_embeddings = self.sentence_model.encode(sentences)
            
            similarities = cosine_similarity(correct_embedding, sentence_embeddings)[0]
            
            # Get sentences with medium similarity
            indexed_similarities = [(i, sim) for i, sim in enumerate(similarities)]
            indexed_similarities.sort(key=lambda x: x[1], reverse=True)
            
            for idx, sim in indexed_similarities[1:]:
                if 0.3 < sim < 0.7 and sentences[idx] != correct_answer:
                    distractors.append(sentences[idx].strip())
                    if len(distractors) >= num_distractors:
                        break
        
        # Method 2: Generate template-based distractors
        if len(distractors) < num_distractors:
            template_distractors = self._generate_template_distractors(question, correct_answer)
            distractors.extend(template_distractors)
        
        # Method 3: Generic distractors if still not enough
        generic_distractors = [
            "This is not mentioned in the patent.",
            "This is outside the scope of the invention.",
            "This refers to a different aspect of the system.",
        ]
        
        for distractor in generic_distractors:
            if len(distractors) >= num_distractors:
                break
            if distractor not in distractors:
                distractors.append(distractor)
        
        return distractors[:num_distractors]
    
    def _generate_template_distractors(self, question, correct_answer):
        """Generate distractors using templates"""
        distractors = []
        
        if 'what is' in question.lower():
            distractors.extend([
                "A traditional software application",
                "A hardware component only",
                "A manual process"
            ])
        elif 'how does' in question.lower():
            distractors.extend([
                "It uses conventional methods only",
                "It requires manual intervention",
                "It operates without any automation"
            ])
        elif 'what are' in question.lower():
            distractors.extend([
                "There are no specific features",
                "Only basic functionality is provided",
                "Standard features are implemented"
            ])
        
        return distractors

class QuestionPostProcessor:
    """Post-process generated questions for quality"""
    
    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            nltk.download('stopwords')
            self.stop_words = set(stopwords.words('english'))
    
    def remove_duplicates(self, questions, similarity_threshold=0.8):
        """Remove duplicate or very similar questions"""
        if not questions:
            return questions
        
        unique_questions = []
        question_texts = []
        
        for question in questions:
            q_text = question.get('question', '').lower()
            
            # Simple similarity check based on word overlap
            is_duplicate = False
            for existing_q in question_texts:
                similarity = self._calculate_similarity(q_text, existing_q)
                if similarity > similarity_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_questions.append(question)
                question_texts.append(q_text)
        
        return unique_questions
    
    def _calculate_similarity(self, text1, text2):
        """Calculate similarity between two texts"""
        words1 = set(word.lower() for word in word_tokenize(text1) if word.isalpha())
        words2 = set(word.lower() for word in word_tokenize(text2) if word.isalpha())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def validate_questions(self, questions, context):
        """Validate that questions can be answered from context"""
        valid_questions = []
        
        for question in questions:
            if self._is_answerable(question.get('question', ''), context):
                valid_questions.append(question)
        
        return valid_questions
    
    def _is_answerable(self, question, context):
        """Check if question can be answered from context"""
        question_words = set(word.lower() for word in word_tokenize(question) 
                           if word.isalpha() and word.lower() not in self.stop_words)
        context_words = set(word.lower() for word in word_tokenize(context) 
                          if word.isalpha())
        
        # Simple heuristic: question should have some word overlap with context
        overlap = question_words.intersection(context_words)
        return len(overlap) >= 1

class PedagogicalQuestionPipeline:
    """Complete pipeline for pedagogically aligned question generation"""
    
    def __init__(self):
        self.difficulty_classifier = DifficultyClassifier()
        self.mcq_generator = MCQGenerator()
        self.postprocessor = QuestionPostProcessor()
    
    def generate_pedagogical_questions(self, text, difficulty_distribution=None, include_mcq=True):
        """
        Generate pedagogically aligned questions
        
        Args:
            text: Input patent text
            difficulty_distribution: Dict with difficulty levels and counts
            include_mcq: Whether to generate MCQs
        """
        if not difficulty_distribution:
            difficulty_distribution = {
                'Beginner': 2,
                'Intermediate': 2,
                'Advanced': 1
            }
        
        all_questions = []
        
        # Generate questions for each difficulty level
        for difficulty, count in difficulty_distribution.items():
            questions = self.difficulty_classifier.generate_difficulty_aware_questions(
                text, target_difficulty=difficulty, num_questions=count
            )
            all_questions.extend(questions)
        
        # Post-process questions
        all_questions = self.postprocessor.remove_duplicates(all_questions)
        all_questions = self.postprocessor.validate_questions(all_questions, text)
        
        # Generate MCQs if requested
        if include_mcq and all_questions:
            mcqs = []
            for question in all_questions[:min(3, len(all_questions))]:
                mcq = self.mcq_generator.generate_mcq(
                    question['question'], 
                    text
                )
                mcq['difficulty'] = question['difficulty']
                mcqs.append(mcq)
            
            all_questions.extend(mcqs)
        
        return all_questions

# Example usage
if __name__ == "__main__":
    print("=== Testing Pedagogical Question Pipeline ===")
    
    sample_text = """
    A machine learning system for patent analysis includes a neural network architecture 
    that processes patent documents to extract key technical features. The system uses 
    natural language processing techniques to identify technical concepts and their 
    relationships.
    """
    
    pipeline = PedagogicalQuestionPipeline()
    questions = pipeline.generate_pedagogical_questions(sample_text)
    
    print(f"\nGenerated {len(questions)} questions:")
    for i, q in enumerate(questions, 1):
        print(f"\n{i}. Question: {q.get('question', 'N/A')}")
        print(f"   Difficulty: {q.get('difficulty', 'N/A')}")
        print(f"   Type: {q.get('type', 'N/A')}")
        
        if q.get('type') == 'multiple_choice':
            print(f"   Options:")
            for j, option in enumerate(q.get('options', []), ord('A')):
                marker = f"{chr(j)}) "
                if j - ord('A') == q.get('correct_answer_index', -1):
                    marker += "✓ "
                print(f"      {marker}{option}")