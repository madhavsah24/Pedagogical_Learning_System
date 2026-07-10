# Week 2.5: Learner Modeling and Personalization (CLEANED VERSION)
# File: learner_modeling.py
# Keep ALL - This is core personalization logic

import json
import numpy as np
from datetime import datetime
from collections import defaultdict
from typing import Dict, List
from pedagogical_alignment import PedagogicalQuestionPipeline

class LearnerProfile:
    """Maintains individual learner profile and learning history"""
    
    def __init__(self, learner_id: str):
        self.learner_id = learner_id
        self.current_level = 'Beginner'
        self.mastery_scores = {
            'Beginner': 0.0,
            'Intermediate': 0.0,
            'Advanced': 0.0
        }
        self.topic_performance = defaultdict(lambda: {'correct': 0, 'total': 0})
        self.question_history = []
        self.learning_gaps = {}
        self.misconceptions = []
        self.preferred_question_types = defaultdict(int)
        self.response_time_avg = {}
        self.created_at = datetime.now().isoformat()
        self.last_updated = datetime.now().isoformat()
    
    def record_attempt(self, question_id: str, question_text: str, topic: str, 
                      difficulty: str, question_type: str, correct: bool, 
                      response_time: float, explanation_used: bool = False):
        """Record a learner's question attempt"""
        
        attempt = {
            'question_id': question_id,
            'question_text': question_text,
            'topic': topic,
            'difficulty': difficulty,
            'question_type': question_type,
            'correct': correct,
            'response_time': response_time,
            'explanation_used': explanation_used,
            'timestamp': datetime.now().isoformat()
        }
        
        self.question_history.append(attempt)
        self.topic_performance[topic]['total'] += 1
        
        if correct:
            self.topic_performance[topic]['correct'] += 1
        else:
            # Record misconception
            self.misconceptions.append({
                'question': question_text,
                'topic': topic,
                'timestamp': datetime.now().isoformat()
            })
        
        # Update response time tracking
        if difficulty not in self.response_time_avg:
            self.response_time_avg[difficulty] = []
        self.response_time_avg[difficulty].append(response_time)
        
        # Track question type preference
        self.preferred_question_types[question_type] += 1
        
        self.last_updated = datetime.now().isoformat()
    
    def get_mastery_score(self, difficulty: str) -> float:
        """Calculate mastery score for a difficulty level"""
        questions_at_level = [q for q in self.question_history 
                             if q['difficulty'] == difficulty]
        
        if not questions_at_level:
            return 0.0
        
        # Recent questions weighted more heavily
        weights = np.exp(np.linspace(0, 1, len(questions_at_level)))
        weights = weights / weights.sum()
        
        scores = [1.0 if q['correct'] else 0.0 for q in questions_at_level]
        mastery = sum(w * s for w, s in zip(weights, scores))
        
        return mastery
    
    def identify_learning_gaps(self, mastery_threshold: float = 0.7) -> Dict:
        """Identify topics where learner is struggling"""
        gaps = {}
        
        for topic, performance in self.topic_performance.items():
            if performance['total'] > 0:
                accuracy = performance['correct'] / performance['total']
                if accuracy < mastery_threshold:
                    gaps[topic] = {
                        'accuracy': accuracy,
                        'total_attempts': performance['total'],
                        'correct': performance['correct']
                    }
        
        self.learning_gaps = gaps
        return gaps
    
    def recommend_next_difficulty(self) -> str:
        """Recommend next difficulty level based on performance"""
        
        beginner_mastery = self.get_mastery_score('Beginner')
        intermediate_mastery = self.get_mastery_score('Intermediate')
        
        # Progression logic
        if beginner_mastery >= 0.8:
            if intermediate_mastery >= 0.8:
                return 'Advanced'
            else:
                return 'Intermediate'
        else:
            return 'Beginner'
    
    def to_dict(self):
        """Convert profile to dictionary for serialization"""
        return {
            'learner_id': self.learner_id,
            'current_level': self.current_level,
            'mastery_scores': {k: float(v) for k, v in self.mastery_scores.items()},
            'topic_performance': dict(self.topic_performance),
            'learning_gaps': self.learning_gaps,
            'misconceptions_count': len(self.misconceptions),
            'question_history_count': len(self.question_history),
            'created_at': self.created_at,
            'last_updated': self.last_updated
        }

class AdaptiveQuestionSequencer:
    """Sequences questions adaptively based on learner profile"""
    
    def __init__(self):
        pass
    
    def sequence_next_questions(self, learner_profile: LearnerProfile, 
                               available_questions: List[Dict], 
                               num_questions: int = 5) -> List[Dict]:
        """Generate adaptive question sequence for learner"""
        
        sequenced = []
        learning_gaps = learner_profile.identify_learning_gaps()
        
        # Rule 1: Address learning gaps first
        gap_questions = self._find_gap_remediation_questions(
            learning_gaps, available_questions
        )
        sequenced.extend(gap_questions[:max(1, num_questions // 3)])
        
        # Rule 2: Progress to next level if mastery achieved
        recommended_level = learner_profile.recommend_next_difficulty()
        level_questions = self._find_difficulty_questions(
            recommended_level, available_questions
        )
        sequenced.extend(level_questions[:max(1, num_questions // 3)])
        
        # Rule 3: Spaced retrieval - revisit previously answered questions
        spacing_questions = self._find_spaced_retrieval_questions(
            learner_profile, available_questions
        )
        sequenced.extend(spacing_questions[:max(1, num_questions // 3)])
        
        # Remove duplicates
        seen = set()
        unique_sequenced = []
        for q in sequenced[:num_questions]:
            q_id = q.get('chunk_id', id(q))
            if q_id not in seen:
                seen.add(q_id)
                unique_sequenced.append(q)
        
        return unique_sequenced
    
    def _find_gap_remediation_questions(self, gaps: Dict, 
                                       questions: List[Dict]) -> List[Dict]:
        """Find questions targeting identified learning gaps"""
        remedial = []
        
        for question in questions:
            topic = question.get('patent_id', '')
            if topic in gaps:
                question_copy = question.copy()
                question_copy['difficulty'] = 'Beginner'
                remedial.append(question_copy)
        
        return remedial
    
    def _find_difficulty_questions(self, target_difficulty: str, 
                                  questions: List[Dict]) -> List[Dict]:
        """Find questions at target difficulty level"""
        matching = []
        
        for question in questions:
            seed_questions = question.get('seed_questions', [])
            for sq in seed_questions:
                if sq.get('difficulty') == target_difficulty:
                    question_copy = question.copy()
                    question_copy['seed_questions'] = [sq]
                    matching.append(question_copy)
        
        return matching
    
    def _find_spaced_retrieval_questions(self, learner_profile: LearnerProfile,
                                        questions: List[Dict]) -> List[Dict]:
        """Find previously answered questions for spaced retrieval"""
        history_topics = {}
        
        for attempt in learner_profile.question_history[-20:]:
            topic = attempt['topic']
            if topic not in history_topics:
                history_topics[topic] = attempt
        
        spaced_questions = []
        for question in questions:
            if question.get('patent_id') in history_topics:
                spaced_questions.append(question)
        
        return spaced_questions

class MisconceptionDetector:
    """Detects and tracks learner misconceptions"""
    
    def __init__(self):
        self.common_misconceptions = {
            'patent_scope': 'Confusing patent scope with patent claims',
            'novelty': 'Misunderstanding what constitutes novel technology',
            'non_obviousness': 'Not recognizing non-obviousness requirement',
            'technical_detail': 'Overlooking important technical details'
        }
    
    def infer_misconception(self, question: str, learner_answer: str, 
                           correct_answer: str) -> Dict:
        """Infer misconception from incorrect response"""
        
        misconception_indicators = {
            'scope_confusion': ['all patents', 'every system', 'always'],
            'overgeneralization': ['all inventions', 'every method'],
            'detail_missing': ['simple', 'basic', 'just'],
        }
        
        detected_misconceptions = []
        answer_lower = learner_answer.lower()
        
        for misconception_type, keywords in misconception_indicators.items():
            if any(keyword in answer_lower for keyword in keywords):
                detected_misconceptions.append(misconception_type)
        
        return {
            'question': question,
            'detected_misconceptions': detected_misconceptions,
            'timestamp': datetime.now().isoformat()
        }
    
    def generate_remediation_explanation(self, misconception: Dict) -> str:
        """Generate targeted explanation for detected misconception"""
        
        detected_list = misconception.get('detected_misconceptions', [])
        if not detected_list:
            return 'Your answer was not quite right. Review the patent text again.'
        
        misconception_type = detected_list[0]
        explanations = {
            'scope_confusion': 'Not all patents cover all systems. Patents have specific scope and claims.',
            'overgeneralization': 'Each invention is unique. Generalizations can miss important distinctions.',
            'detail_missing': 'Technical details matter. Overlooking them can lead to misunderstanding.'
        }
        return explanations.get(misconception_type, 'Review the correct answer carefully.')

class PersonalizedPedagogicalPipeline:
    """Integrates learner modeling with pedagogical question generation"""
    
    def __init__(self):
        self.sequencer = AdaptiveQuestionSequencer()
        self.misconception_detector = MisconceptionDetector()
        self.question_generator = PedagogicalQuestionPipeline()
    
    def generate_personalized_session(self, learner_id: str, 
                                     learner_profile: LearnerProfile,
                                     available_questions: List[Dict],
                                     session_length: int = 5) -> Dict:
        """Generate personalized learning session for specific learner"""
        
        text_to_use = available_questions[0].get('text', '') if available_questions else ''
        questions = []
        
        if text_to_use:
            # Create distribution based on learner's recommended level
            recommended_level = learner_profile.recommend_next_difficulty()
            difficulty_distribution = {'Beginner': 0, 'Intermediate': 0, 'Advanced': 0}
            
            if recommended_level == 'Beginner':
                difficulty_distribution.update({'Beginner': session_length - 2, 'Intermediate': 2})
            elif recommended_level == 'Intermediate':
                difficulty_distribution.update({'Beginner': 1, 'Intermediate': session_length - 2, 'Advanced': 1})
            else:
                difficulty_distribution.update({'Intermediate': 2, 'Advanced': session_length - 2})
            
            # Ensure no negative numbers
            difficulty_distribution = {k: max(0, v) for k, v in difficulty_distribution.items()}
            
            questions = self.question_generator.generate_pedagogical_questions(
                text_to_use, 
                difficulty_distribution=difficulty_distribution,
                include_mcq=True
            )
        
        session = {
            'learner_id': learner_id,
            'session_id': f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'timestamp': datetime.now().isoformat(),
            'questions': questions,
            'recommended_difficulty': learner_profile.recommend_next_difficulty(),
            'learning_goals': list(learner_profile.identify_learning_gaps().keys())[:3],
            'session_type': self._determine_session_type(learner_profile)
        }
        
        return session
    
    def _determine_session_type(self, learner_profile: LearnerProfile) -> str:
        """Determine type of learning session"""
        gaps = learner_profile.identify_learning_gaps()
        
        if gaps:
            return 'remedial'
        elif learner_profile.recommend_next_difficulty() == 'Advanced':
            return 'challenge'
        else:
            return 'progression'
    
    def process_learner_response(self, learner_profile: LearnerProfile,
                                question: str, learner_answer: str,
                                correct_answer: str, response_time: float,
                                question_id: str, topic: str,
                                difficulty: str, question_type: str) -> Dict:
        """Process learner response and update profile"""
        
        correct = self._check_answer(learner_answer, correct_answer)
        
        # Record attempt
        learner_profile.record_attempt(
            question_id, question, topic, difficulty, 
            question_type, correct, response_time
        )
        
        feedback = {
            'correct': correct,
            'response_time': response_time,
            'timestamp': datetime.now().isoformat()
        }
        
        if not correct:
            # Detect misconception
            misconception = self.misconception_detector.infer_misconception(
                question, learner_answer, correct_answer
            )
            feedback['misconception_detected'] = misconception
            feedback['remediation'] = self.misconception_detector.generate_remediation_explanation(
                misconception
            )
        
        return feedback
    
    def _check_answer(self, learner_answer: str, correct_answer: str) -> bool:
        """Simple answer checking"""
        correct_words = set(correct_answer.lower().split())
        learner_words = set(learner_answer.lower().split())
        
        overlap = len(correct_words.intersection(learner_words))
        return overlap > len(correct_words) * 0.5

if __name__ == "__main__":
    # Test learner profile
    learner = LearnerProfile("learner_001")
    
    learner.record_attempt(
        "q1", "What is a patent?", "patents_101", 
        "Beginner", "multiple_choice", True, 15.3
    )
    
    print("Learner Profile:")
    print(json.dumps(learner.to_dict(), indent=2))
    
    print(f"\nRecommended Next Difficulty: {learner.recommend_next_difficulty()}")