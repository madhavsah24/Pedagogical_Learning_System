# Week 4: Personalized Learning Demo (CLEANED - Main Interface)
# File: personalized_learning_demo.py
# SIMPLIFIED: Now imports from deep_dive_topic_system instead of duplicating

import streamlit as st
import json
import pandas as pd
from datetime import datetime
import os
import plotly.express as px

from learner_modeling import (
    LearnerProfile, 
    AdaptiveQuestionSequencer,
    MisconceptionDetector,
    PersonalizedPedagogicalPipeline
)
from adaptive_pedagogical_model import TextComplexityAnalyzer
from deep_dive_topic_system import TopicHierarchy

class PersonalizedLearningInterface:
    """Interactive personalized learning interface"""
    
    def __init__(self):
        self.sequencer = AdaptiveQuestionSequencer()
        self.misconception_detector = MisconceptionDetector()
        self.pedagogical_pipeline = PersonalizedPedagogicalPipeline()
        self.complexity_analyzer = TextComplexityAnalyzer()
        
        # Use TopicHierarchy instead of duplicating content
        self.hierarchy = TopicHierarchy()
        self.learner_profiles = {}
    
    def load_or_create_learner(self, learner_id: str) -> LearnerProfile:
        """Load existing learner or create new profile"""
        profile_path = f"learner_profiles/{learner_id}.json"
        
        if os.path.exists(profile_path):
            with open(profile_path, 'r') as f:
                profile_data = json.load(f)
            
            learner = LearnerProfile(learner_id)
            learner.current_level = profile_data.get('current_level', 'Beginner')
            learner.question_history = profile_data.get('question_history', [])
            learner.topic_performance = profile_data.get('topic_performance', {})
            return learner
        
        return LearnerProfile(learner_id)
    
    def save_learner_profile(self, learner: LearnerProfile):
        """Save learner profile to disk"""
        os.makedirs('learner_profiles', exist_ok=True)
        profile_path = f"learner_profiles/{learner.learner_id}.json"
        
        with open(profile_path, 'w') as f:
            json.dump(learner.to_dict(), f, indent=2)
    
    def get_topic_content(self, topic_path: list) -> str:
        """Get content for a topic from hierarchy"""
        topic = self.hierarchy.get_topic_path(topic_path)
        if topic:
            return topic.get('content', '')
        return ''

def create_personalized_demo():
    """Create Streamlit personalized learning demo"""
    
    st.set_page_config(
        page_title="Personalized Patent Learning",
        page_icon="📚",
        layout="wide"
    )
    
    st.title("📚 Personalized Patent Question Generator")
    st.subheader("Adaptive Learning with Pedagogical Question Generation")
    
    # Initialize interface
    if 'interface' not in st.session_state:
        st.session_state.interface = PersonalizedLearningInterface()
    if 'learner' not in st.session_state:
        st.session_state.learner = None
    
    interface = st.session_state.interface
    
    # Sidebar: Learner Management
    with st.sidebar:
        st.header("👤 Learner Profile")
        
        learner_id = st.text_input(
            "Enter or Create Learner ID",
            value="learner_001",
            help="Unique identifier for this learner"
        )
        
        if st.button("Load/Create Profile", use_container_width=True):
            st.session_state.learner = interface.load_or_create_learner(learner_id)
            st.success(f"Loaded profile for {learner_id}")
        
        if st.session_state.learner:
            learner = st.session_state.learner
            
            st.divider()
            st.subheader("Current Status")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Current Level", learner.current_level)
                st.metric("Total Questions", len(learner.question_history))
            
            with col2:
                beginner_score = learner.get_mastery_score('Beginner')
                st.metric("Beginner Mastery", f"{beginner_score:.1%}")
                
                intermediate_score = learner.get_mastery_score('Intermediate')
                st.metric("Intermediate", f"{intermediate_score:.1%}")
            
            # Recommend next level
            recommended = learner.recommend_next_difficulty()
            st.info(f"💡 Recommended Next: {recommended}")
            
            # Learning gaps
            gaps = learner.identify_learning_gaps()
            if gaps:
                st.warning(f"⚠️ Learning Gaps: {len(gaps)}")
    
    if not st.session_state.learner:
        st.info("👈 Please load or create a learner profile using the sidebar.")
        return
    
    learner = st.session_state.learner
    
    # Main Content Tabs
    tab1, tab2, tab3 = st.tabs(
        ["📖 Learning Session", "📊 Progress Analytics", "🎯 Learning Gaps"]
    )
    
    with tab1:
        st.header("🎓 Adaptive Learning Session")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📌 Select Topic")
            
            # Get main topics from hierarchy
            main_topics = list(interface.hierarchy.topic_tree.keys())
            selected_main = st.selectbox(
                "Choose Main Topic",
                main_topics,
                key="main_topic_selector"
            )
            
            # Get subtopics
            if selected_main:
                subtopics = interface.hierarchy.get_all_subtopics([selected_main])
                
                if subtopics:
                    selected_sub = st.selectbox(
                        "Choose Sub-Topic",
                        subtopics,
                        key="subtopic_selector"
                    )
                    
                    # Get content
                    topic_path = [selected_main, selected_sub]
                    patent_text = interface.get_topic_content(topic_path)
                    
                    st.text_area(
                        f"Content: {selected_sub}",
                        value=patent_text.strip(),
                        height=200,
                        key="patent_text_display"
                    )
                else:
                    patent_text = ""
                    st.warning("No sub-topics available.")
        
        with col2:
            st.subheader("⚙️ Settings")
            
            num_questions = st.slider("Questions", 1, 10, 5)
            include_mcq = st.checkbox("Include MCQs", value=True)
            show_explanations = st.checkbox("Show Explanations", value=True)
        
        if st.button("🚀 Generate Session", use_container_width=True, type="primary"):
            if not patent_text or not patent_text.strip():
                st.warning("⚠️ Please select a topic with content.")
            else:
                with st.spinner("Generating personalized questions..."):
                    topic_id = f"{selected_main}_{selected_sub}".replace(" ", "_").lower()
                    
                    # Generate session
                    session = interface.pedagogical_pipeline.generate_personalized_session(
                        learner.learner_id,
                        learner,
                        [{"text": patent_text, "patent_id": topic_id}],
                        num_questions
                    )
                    
                    st.session_state.current_session = session
                    st.session_state.current_topic_id = topic_id
                    st.session_state.patent_text = patent_text
                    st.success(f"✅ Generated {len(session.get('questions', []))} questions")
        
        # Display questions
        if 'current_session' in st.session_state:
            session = st.session_state.current_session
            patent_text = st.session_state.patent_text
            
            st.divider()
            st.subheader(f"❓ Questions ({session.get('session_type', 'adaptive').title()})")
            
            # Show complexity
            complexity = interface.complexity_analyzer.calculate_complexity_score(patent_text)
            st.metric("Text Complexity", f"{complexity:.2f}/1.0")
            
            # Display questions
            questions = session.get('questions', [])
            for idx, question_data in enumerate(questions[:num_questions]):
                
                with st.expander(f"Q{idx + 1} - {question_data.get('difficulty', 'N/A')}", expanded=(idx == 0)):
                    
                    question_text = question_data.get('question', f"Question {idx + 1}")
                    st.write(f"**{question_text}**")
                    
                    # MCQ or Open-ended
                    if question_data.get('type') == 'multiple_choice':
                        options = question_data.get('options', [])
                        
                        for i, option in enumerate(options):
                            st.write(f"{chr(65+i)}) {option}")
                        
                        learner_answer = st.radio(
                            "Select your answer:",
                            options,
                            key=f"mcq_answer_{idx}",
                            index=None
                        )
                        
                        correct_answer_idx = question_data.get('correct_answer_index', 0)
                        correct_answer = options[correct_answer_idx] if correct_answer_idx < len(options) else options[0]
                    else:
                        learner_answer = st.text_area(
                            "Your Answer:",
                            key=f"answer_{idx}",
                            height=80
                        )
                        correct_answer = patent_text.split('.')[0] if '.' in patent_text else patent_text[:100]
                    
                    if st.button("Submit Answer", key=f"submit_{idx}", use_container_width=True):
                        if not learner_answer:
                            st.warning("Please provide an answer.")
                        else:
                            # Process response
                            feedback = interface.pedagogical_pipeline.process_learner_response(
                                learner,
                                question_text,
                                str(learner_answer),
                                correct_answer,
                                response_time=15.0,
                                question_id=f"q_{idx}",
                                topic=st.session_state.get('current_topic_id', 'unknown'),
                                difficulty=question_data.get('difficulty', 'Intermediate'),
                                question_type=question_data.get('type', 'open_ended')
                            )
                            
                            if feedback['correct']:
                                st.success("✅ Correct!")
                            else:
                                st.error("❌ Incorrect")
                                if 'remediation' in feedback:
                                    st.info(f"💡 {feedback['remediation']}")
                            
                            # Save profile
                            interface.save_learner_profile(learner)
    
    with tab2:
        st.header("📊 Progress Analytics")
        
        if len(learner.question_history) > 0:
            # Performance by difficulty
            difficulty_performance = {}
            for difficulty in ['Beginner', 'Intermediate', 'Advanced']:
                questions = [q for q in learner.question_history if q['difficulty'] == difficulty]
                if questions:
                    correct = sum(1 for q in questions if q['correct'])
                    difficulty_performance[difficulty] = {
                        'Correct': correct,
                        'Total': len(questions),
                        'Accuracy': correct / len(questions)
                    }
            
            if difficulty_performance:
                df = pd.DataFrame(difficulty_performance).T
                
                fig = px.bar(
                    df,
                    y=['Correct', 'Total'],
                    title="Performance by Difficulty",
                    barmode='group'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Mastery scores
            mastery_data = {
                'Difficulty': ['Beginner', 'Intermediate', 'Advanced'],
                'Mastery': [
                    learner.get_mastery_score('Beginner'),
                    learner.get_mastery_score('Intermediate'),
                    learner.get_mastery_score('Advanced')
                ]
            }
            
            fig = px.bar(
                mastery_data,
                x='Difficulty',
                y='Mastery',
                title="Mastery Scores",
                color='Mastery'
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No questions attempted yet.")
    
    with tab3:
        st.header("🎯 Learning Gaps")
        
        gaps = learner.identify_learning_gaps()
        
        if gaps:
            for topic, gap_info in gaps.items():
                with st.expander(f"Topic: {topic}"):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Accuracy", f"{gap_info['accuracy']:.1%}")
                    with col2:
                        st.metric("Attempts", gap_info['total_attempts'])
                    with col3:
                        st.metric("Correct", gap_info['correct'])
                    
                    st.info("💡 Recommendation: Practice more at Beginner level.")
        else:
            st.success("✅ No learning gaps detected!")

if __name__ == "__main__":
    create_personalized_demo()