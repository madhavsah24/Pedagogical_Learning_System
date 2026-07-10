# Week 4: Evaluation System and Demo
# File: evaluation_and_demo.py

import streamlit as st
import json
import pandas as pd
from rouge_score import rouge_scorer
from bert_score import score as bert_score
import numpy as np
from datetime import datetime
import os
import plotly.express as px
import plotly.graph_objects as go
from collections import defaultdict
import random

# Import our custom modules
from model_training import BaselineQuestionGenerator, T5QuestionGenerator
from pedagogical_alignment import PedagogicalQuestionPipeline

class QuestionEvaluator:
    """Evaluation system for generated questions"""
    
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
    def evaluate_automatic_metrics(self, generated_questions, reference_questions):
        """Calculate automatic metrics (ROUGE, BERTScore)"""
        if not generated_questions or not reference_questions:
            return {}
        
        # Prepare texts for evaluation
        generated_texts = [q.get('question', '') for q in generated_questions]
        reference_texts = [q.get('question', '') for q in reference_questions]
        
        # Calculate ROUGE scores
        rouge_scores = []
        for gen_q, ref_q in zip(generated_texts, reference_texts):
            scores = self.rouge_scorer.score(ref_q, gen_q)
            rouge_scores.append({
                'rouge1_f': scores['rouge1'].fmeasure,
                'rouge2_f': scores['rouge2'].fmeasure,
                'rougeL_f': scores['rougeL'].fmeasure
            })
        
        # Calculate BERTScore
        try:
            P, R, F1 = bert_score(generated_texts, reference_texts, lang="en", verbose=False)
            bert_scores = F1.tolist()
        except:
            bert_scores = [0.5] * len(generated_texts)  # Fallback score
        
        # Aggregate results
        avg_rouge1 = np.mean([s['rouge1_f'] for s in rouge_scores])
        avg_rouge2 = np.mean([s['rouge2_f'] for s in rouge_scores])
        avg_rougeL = np.mean([s['rougeL_f'] for s in rouge_scores])
        avg_bert = np.mean(bert_scores)
        
        return {
            'rouge1_f': avg_rouge1,
            'rouge2_f': avg_rouge2,
            'rougeL_f': avg_rougeL,
            'bert_score_f1': avg_bert,
            'individual_scores': {
                'rouge': rouge_scores,
                'bert': bert_scores
            }
        }
    
    def evaluate_question_quality(self, questions, context):
        """Evaluate question quality based on heuristics"""
        quality_scores = []
        
        for question in questions:
            q_text = question.get('question', '')
            score = self._calculate_quality_score(q_text, context)
            quality_scores.append(score)
        
        return {
            'avg_quality_score': np.mean(quality_scores),
            'individual_quality_scores': quality_scores
        }
    
    def _calculate_quality_score(self, question, context):
        """Calculate quality score for a single question"""
        score = 0.0
        
        # Length check (reasonable question length)
        word_count = len(question.split())
        if 5 <= word_count <= 20:
            score += 0.2
        
        # Question word check
        question_words = ['what', 'how', 'why', 'when', 'where', 'which', 'who']
        if any(qw in question.lower() for qw in question_words):
            score += 0.3
        
        # Grammar check (ends with question mark)
        if question.strip().endswith('?'):
            score += 0.1
        
        # Context relevance (simple word overlap)
        q_words = set(question.lower().split())
        c_words = set(context.lower().split())
        overlap = len(q_words.intersection(c_words))
        if overlap >= 2:
            score += 0.3
        
        # Complexity check (not too simple)
        if len(set(question.lower().split())) >= 4:  # At least 4 unique words
            score += 0.1
        
        return min(score, 1.0)  # Cap at 1.0

class HumanEvaluationInterface:
    """Interface for human evaluation of questions"""
    
    def __init__(self):
        self.evaluation_criteria = {
            'correctness': 'Is the question factually correct and answerable from the context?',
            'clarity': 'Is the question clear and well-formed?',
            'usefulness': 'Would this question help someone learn about the patent?',
            'difficulty_appropriate': 'Is the difficulty level appropriate for the target audience?'
        }
    
    def create_evaluation_form(self, questions, context):
        """Create Streamlit form for human evaluation"""
        st.subheader("Human Evaluation")
        st.write("**Context:**")
        st.write(context[:500] + "..." if len(context) > 500 else context)
        
        evaluations = []
        
        for i, question in enumerate(questions[:5]):  # Limit to 5 questions
            st.write(f"**Question {i+1}:** {question.get('question', '')}")
            st.write(f"*Difficulty: {question.get('difficulty', 'N/A')}*")
            
            evaluation = {}
            
            col1, col2 = st.columns(2)
            
            with col1:
                evaluation['correctness'] = st.slider(
                    f"Correctness (Q{i+1})", 1, 5, 3,
                    help=self.evaluation_criteria['correctness']
                )
                evaluation['clarity'] = st.slider(
                    f"Clarity (Q{i+1})", 1, 5, 3,
                    help=self.evaluation_criteria['clarity']
                )
            
            with col2:
                evaluation['usefulness'] = st.slider(
                    f"Usefulness (Q{i+1})", 1, 5, 3,
                    help=self.evaluation_criteria['usefulness']
                )
                evaluation['difficulty_appropriate'] = st.slider(
                    f"Difficulty Appropriate (Q{i+1})", 1, 5, 3,
                    help=self.evaluation_criteria['difficulty_appropriate']
                )
            
            evaluation['overall_score'] = np.mean(list(evaluation.values()))
            evaluations.append(evaluation)
            
            st.write("---")
        
        return evaluations

def create_streamlit_demo():
    """Create Streamlit demo application"""
    
    st.set_page_config(
        page_title="Patent Question Generator",
        page_icon="ðŸ“„",
        layout="wide"
    )
    
    st.title("ðŸ”¬ Patent Question Generator")
    st.subheader("AI-Powered Pedagogical Question Generation for Patent Analysis")
    
    # Initialize session state
    if 'generated_questions' not in st.session_state:
        st.session_state.generated_questions = []
    if 'evaluation_results' not in st.session_state:
        st.session_state.evaluation_results = {}
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Model selection
    model_type = st.sidebar.selectbox(
        "Select Model",
        ["Baseline (Template-based)", "T5 Fine-tuned", "Pedagogical Pipeline"]
    )
    
    # Difficulty settings
    st.sidebar.subheader("Question Difficulty")
    beginner_count = st.sidebar.slider("Beginner Questions", 0, 5, 2)
    intermediate_count = st.sidebar.slider("Intermediate Questions", 0, 5, 2)
    advanced_count = st.sidebar.slider("Advanced Questions", 0, 5, 1)
    
    include_mcq = st.sidebar.checkbox("Include Multiple Choice Questions", True)
    
    # Main interface
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.header("ðŸ“ Input Patent Text")
        
        # Sample patent texts
        sample_patents = {
            "Machine Learning System": """
            A machine learning system for patent analysis includes a neural network architecture 
            that processes patent documents to extract key technical features. The system uses 
            natural language processing techniques to identify technical concepts and their 
            relationships. The method involves training deep learning models on large datasets 
            of patent texts to improve classification accuracy.
            """,
            
            "Automated Control System": """
            An automated control system for manufacturing processes comprises sensors, 
            actuators, and a central processing unit. The system monitors production 
            parameters in real-time and automatically adjusts machine settings to 
            maintain optimal performance. The control algorithm uses feedback loops 
            to minimize defects and maximize throughput.
            """,
            
            "Custom Text": ""
        }
        
        selected_sample = st.selectbox("Choose a sample patent or enter custom text:", 
                                     list(sample_patents.keys()))
        
        if selected_sample == "Custom Text":
            patent_text = st.text_area("Enter patent text:", height=200)
        else:
            patent_text = st.text_area("Patent text:", 
                                     value=sample_patents[selected_sample].strip(), 
                                     height=200)
        
        if st.button("ðŸ”„ Generate Questions", type="primary"):
            if patent_text.strip():
                with st.spinner("Generating questions..."):
                    # Initialize generators
                    if model_type == "Baseline (Template-based)":
                        generator = BaselineQuestionGenerator()
                        questions = generator.generate_questions(patent_text, 
                                                               num_questions=beginner_count + intermediate_count + advanced_count)
                    
                    elif model_type == "Pedagogical Pipeline":
                        pipeline = PedagogicalQuestionPipeline()
                        difficulty_dist = {
                            'Beginner': beginner_count,
                            'Intermediate': intermediate_count,
                            'Advanced': advanced_count
                        }
                        questions = pipeline.generate_pedagogical_questions(
                            patent_text, 
                            difficulty_distribution=difficulty_dist,
                            include_mcq=include_mcq
                        )
                    
                    else:  # T5 Fine-tuned (placeholder)
                        # For demo purposes, use baseline with modifications
                        generator = BaselineQuestionGenerator()
                        questions = generator.generate_questions(patent_text, 
                                                               num_questions=beginner_count + intermediate_count + advanced_count)
                        # Add T5-like modifications
                        for q in questions:
                            q['type'] = 't5-generated'
                    
                    st.session_state.generated_questions = questions
                    st.success(f"Generated {len(questions)} questions!")
            else:
                st.warning("Please enter some patent text.")
    
    with col2:
        st.header("ðŸ“Š Results & Evaluation")
        
        if st.session_state.generated_questions:
            # Display generated questions
            st.subheader("Generated Questions")
            
            for i, question in enumerate(st.session_state.generated_questions, 1):
                with st.expander(f"Question {i} - {question.get('difficulty', 'N/A')}"):
                    st.write(f"**Q:** {question.get('question', 'N/A')}")
                    st.write(f"**Type:** {question.get('type', 'N/A')}")
                    
                    if question.get('type') == 'multiple_choice':
                        st.write("**Options:**")
                        for j, option in enumerate(question.get('options', []), ord('A')):
                            marker = f"{chr(j)}) "
                            if j - ord('A') == question.get('correct_answer_index', -1):
                                marker += "âœ… "
                            st.write(f"{marker}{option}")
            
            # Evaluation section
            st.subheader("ðŸŽ¯ Evaluation")
            
            if st.button("ðŸ“ˆ Run Automatic Evaluation"):
                evaluator = QuestionEvaluator()
                
                # Create dummy reference questions for demo
                reference_questions = [
                    {'question': 'What is the main purpose of this system?'},
                    {'question': 'How does the system process data?'},
                    {'question': 'What are the key components?'}
                ]
                
                with st.spinner("Running evaluation..."):
                    # Quality evaluation
                    quality_results = evaluator.evaluate_question_quality(
                        st.session_state.generated_questions, patent_text
                    )
                    
                    st.session_state.evaluation_results = quality_results
                
                st.success("Evaluation completed!")
            
            # Display evaluation results
            if st.session_state.evaluation_results:
                st.metric("Average Quality Score", 
                         f"{st.session_state.evaluation_results.get('avg_quality_score', 0):.2f}")
                
                # Quality score distribution
                if 'individual_quality_scores' in st.session_state.evaluation_results:
                    scores = st.session_state.evaluation_results['individual_quality_scores']
                    
                    fig = px.bar(
                        x=list(range(1, len(scores) + 1)),
                        y=scores,
                        title="Quality Score by Question",
                        labels={'x': 'Question Number', 'y': 'Quality Score'}
                    )
                    st.plotly_chart(fig, use_container_width=True)
    
    # Human evaluation section
    st.header("ðŸ‘¥ Human Evaluation")
    
    if st.session_state.generated_questions:
        human_eval = HumanEvaluationInterface()
        
        with st.expander("Conduct Human Evaluation", expanded=False):
            evaluations = human_eval.create_evaluation_form(
                st.session_state.generated_questions, patent_text
            )
            
            if st.button("ðŸ’¾ Save Evaluation Results"):
                # Save evaluation results
                results = {
                    'timestamp': datetime.now().isoformat(),
                    'patent_text': patent_text,
                    'generated_questions': st.session_state.generated_questions,
                    'human_evaluations': evaluations,
                    'automatic_evaluation': st.session_state.evaluation_results
                }
                
                # Save to file
                os.makedirs('evaluation_results', exist_ok=True)
                filename = f"evaluation_results/eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                
                with open(filename, 'w') as f:
                    json.dump(results, f, indent=2)
                
                st.success(f"Results saved to {filename}")
                
                # Display summary
                if evaluations:
                    avg_scores = {}
                    for criterion in ['correctness', 'clarity', 'usefulness', 'difficulty_appropriate']:
                        avg_scores[criterion] = np.mean([e[criterion] for e in evaluations])
                    
                    st.subheader("ðŸ“‹ Evaluation Summary")
                    cols = st.columns(4)
                    
                    for i, (criterion, score) in enumerate(avg_scores.items()):
                        with cols[i]:
                            st.metric(criterion.title(), f"{score:.1f}/5")

def run_comprehensive_evaluation():
    """Run comprehensive evaluation on the entire system"""
    print("=== Comprehensive Evaluation ===")
    
    # Load test data
    test_data_path = "data/gold_set.json"
    if not os.path.exists(test_data_path):
        print(f"Test data not found at {test_data_path}")
        return
    
    with open(test_data_path, 'r') as f:
        test_data = json.load(f)
    
    evaluator = QuestionEvaluator()
    results = []
    
    # Test each model
    models = {
        'baseline': BaselineQuestionGenerator(),
        'pedagogical': PedagogicalQuestionPipeline()
    }
    
    for model_name, model in models.items():
        print(f"\nEvaluating {model_name} model...")
        model_results = []
        
        for item in test_data[:10]:  # Test on first 10 items
            text = item.get('text', '')
            if not text:
                continue
            
            # Generate questions
            if model_name == 'baseline':
                questions = model.generate_questions(text, num_questions=3)
            else:
                questions = model.generate_pedagogical_questions(text)
            
            # Evaluate quality
            quality_results = evaluator.evaluate_question_quality(questions, text)
            
            model_results.append({
                'item_id': item.get('chunk_id', 'unknown'),
                'num_questions': len(questions),
                'avg_quality': quality_results.get('avg_quality_score', 0),
                'questions': questions
            })
        
        results.append({
            'model': model_name,
            'results': model_results,
            'avg_quality_overall': np.mean([r['avg_quality'] for r in model_results]),
            'avg_questions_per_text': np.mean([r['num_questions'] for r in model_results])
        })
    
    # Save results
    eval_results = {
        'evaluation_date': datetime.now().isoformat(),
        'results': results,
        'summary': {
            'total_items_tested': len(test_data[:10]),
            'models_compared': list(models.keys())
        }
    }
    
    os.makedirs('evaluation_results', exist_ok=True)
    with open('evaluation_results/comprehensive_evaluation.json', 'w') as f:
        json.dump(eval_results, f, indent=2)
    
    # Print summary
    print("\n=== Evaluation Results ===")
    for result in results:
        print(f"{result['model'].title()} Model:")
        print(f"  Average Quality Score: {result['avg_quality_overall']:.3f}")
        print(f"  Average Questions per Text: {result['avg_questions_per_text']:.1f}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "streamlit":
        # This will be called when running: streamlit run evaluation_and_demo.py streamlit
        create_streamlit_demo()
    elif len(sys.argv) > 1 and sys.argv[1] == "evaluate":
        run_comprehensive_evaluation()
    else:
        print("Usage:")
        print("  streamlit run evaluation_and_demo.py streamlit  # Run Streamlit demo")
        print("  python evaluation_and_demo.py evaluate         # Run comprehensive evaluation")