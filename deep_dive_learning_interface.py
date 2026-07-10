# Enhanced Streamlit Interface with Deep-Dive Learning
# File: deep_dive_learning_interface.py

import streamlit as st
import json
import pandas as pd
from datetime import datetime
import plotly.graph_objects as go
from collections import defaultdict

# Import the deep-dive system
from deep_dive_topic_system import (
    TopicHierarchy,
    DeepDiveQuestionGenerator,
    DeepDiveLearningSession
)

# Import existing systems
from learner_modeling import LearnerProfile
from pedagogical_alignment import PedagogicalQuestionPipeline


def initialize_session_state():
    """Initialize Streamlit session state variables"""
    if 'hierarchy' not in st.session_state:
        st.session_state.hierarchy = TopicHierarchy()
    
    if 'question_generator' not in st.session_state:
        st.session_state.question_generator = DeepDiveQuestionGenerator(
            st.session_state.hierarchy
        )
    
    if 'deep_dive_session' not in st.session_state:
        st.session_state.deep_dive_session = None
    
    if 'current_learning_unit' not in st.session_state:
        st.session_state.current_learning_unit = None
    
    if 'learner_profile' not in st.session_state:
        st.session_state.learner_profile = LearnerProfile("default_learner")
    
    if 'breadcrumb_path' not in st.session_state:
        st.session_state.breadcrumb_path = []
    
    if 'answered_questions' not in st.session_state:
        st.session_state.answered_questions = {}


def render_topic_explorer():
    """Render interactive topic explorer for selecting deep-dive topics"""
    st.header("🎯 Select Your Deep-Dive Topic")
    
    hierarchy = st.session_state.hierarchy
    
    # Display main topics
    main_topics = list(hierarchy.topic_tree.keys())
    
    col1, col2 = st.columns([2, 3])
    
    with col1:
        st.subheader("📚 Available Topics")
        
        selected_main = st.radio(
            "Choose a main topic area:",
            main_topics,
            key="main_topic_selector"
        )
        
        if selected_main:
            st.session_state.breadcrumb_path = [selected_main]
            
            # Show subtopics recursively
            current_path = [selected_main]
            render_subtopic_tree(current_path, hierarchy)
    
    with col2:
        st.subheader("🔍 Topic Preview")
        
        if st.session_state.breadcrumb_path:
            topic = hierarchy.get_topic_path(st.session_state.breadcrumb_path)
            
            if topic:
                st.markdown(f"**Current Selection:** {' → '.join(st.session_state.breadcrumb_path)}")
                st.markdown(f"**Description:** {topic.get('description', 'No description')}")
                st.markdown(f"**Level:** {topic.get('level', 0)}")
                
                if 'difficulty' in topic:
                    st.markdown(f"**Difficulty:** {topic['difficulty']}")
                
                if 'estimated_time' in topic:
                    st.markdown(f"**Estimated Time:** {topic['estimated_time']}")
                
                # Show learning sequence
                if st.checkbox("Preview Learning Path", key="preview_path"):
                    sequence = hierarchy.get_learning_sequence(st.session_state.breadcrumb_path)
                    st.markdown(f"**Complete Learning Path ({len(sequence)} topics):**")
                    
                    for i, item in enumerate(sequence[:10], 1):
                        indent = "  " * item['level']
                        st.markdown(f"{indent}{i}. {item['name']}")
                    
                    if len(sequence) > 10:
                        st.markdown(f"   ... and {len(sequence) - 10} more topics")
                
                # Start deep-dive button
                st.markdown("---")
                if st.button("🚀 Start Deep-Dive Learning", type="primary", use_container_width=True):
                    # Initialize deep-dive session
                    session = DeepDiveLearningSession(hierarchy)
                    result = session.start_session(st.session_state.breadcrumb_path)
                    
                    st.session_state.deep_dive_session = session
                    st.session_state.current_learning_unit = session.get_next_learning_unit()
                    
                    st.success(f"✅ {result['message']}")
                    st.rerun()


def render_subtopic_tree(current_path, hierarchy, max_depth=3):
    """Recursively render subtopic selection tree"""
    if len(current_path) >= max_depth:
        return
    
    subtopics = hierarchy.get_all_subtopics(current_path)
    
    if subtopics:
        st.markdown(f"**Level {len(current_path)} Topics:**")
        
        selected_sub = st.radio(
            f"Choose a subtopic:",
            ["(None)"] + subtopics,
            key=f"subtopic_{'_'.join(current_path)}"
        )
        
        if selected_sub and selected_sub != "(None)":
            new_path = current_path + [selected_sub]
            st.session_state.breadcrumb_path = new_path
            
            # Recursively show next level
            render_subtopic_tree(new_path, hierarchy, max_depth)


def render_learning_unit():
    """Render current learning unit with content and questions"""
    if not st.session_state.current_learning_unit:
        st.info("Please select a topic to start learning.")
        return
    
    unit = st.session_state.current_learning_unit
    
    if unit.get("completed"):
        st.success("🎉 " + unit["message"])
        
        if st.button("View Session Summary"):
            render_session_summary()
        
        if st.button("Start New Deep-Dive"):
            st.session_state.deep_dive_session = None
            st.session_state.current_learning_unit = None
            st.rerun()
        
        return
    
    # Display breadcrumb navigation
    st.markdown("### 📍 Current Location")
    breadcrumb = " → ".join(unit["topic_path"])
    st.markdown(f"**{breadcrumb}**")
    st.markdown(f"*Level {unit['topic_level']} | {unit['description']}*")
    
    st.markdown("---")
    
    # Tabs for content and questions
    tab1, tab2, tab3 = st.tabs(["📖 Learn", "❓ Practice", "📊 Progress"])
    
    with tab1:
        render_content_section(unit)
    
    with tab2:
        render_questions_section(unit)
    
    with tab3:
        render_progress_section()


def render_content_section(unit):
    """Render the learning content for current topic"""
    st.subheader(f"📖 {unit['topic_name']}")
    
    # Display content
    if unit.get("content"):
        with st.container():
            st.markdown(unit["content"])
    
    # Display key concepts
    if unit.get("key_concepts"):
        st.markdown("### 🔑 Key Concepts")
        
        for i, concept in enumerate(unit["key_concepts"], 1):
            st.markdown(f"{i}. **{concept}**")
    
    # Navigation buttons
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("⬅️ Previous Topic", use_container_width=True):
            # Go back in learning sequence
            st.info("Previous topic navigation - to be implemented")
    
    with col2:
        if st.button("✅ Mark Complete & Continue", use_container_width=True, type="primary"):
            # Mark topic as complete and move to next
            session = st.session_state.deep_dive_session
            session.complete_topic(unit["topic_name"], {"status": "completed"})
            
            # Get next learning unit
            st.session_state.current_learning_unit = session.get_next_learning_unit()
            st.rerun()


def render_questions_section(unit):
    """Render practice questions for current topic"""
    st.subheader(f"❓ Practice Questions for {unit['topic_name']}")
    
    questions = unit.get("questions", [])
    
    if not questions:
        st.info("No questions available for this topic yet.")
        return
    
    # Difficulty selector
    difficulty = st.selectbox(
        "Select Difficulty Level:",
        ["Beginner", "Intermediate", "Advanced"],
        index=1,
        key="question_difficulty"
    )
    
    # Regenerate questions if difficulty changed
    if st.button("🔄 Generate New Questions"):
        new_questions = st.session_state.question_generator.generate_deep_dive_questions(
            unit["topic_path"],
            difficulty=difficulty,
            num_questions=5
        )
        unit["questions"] = new_questions
        st.rerun()
    
    st.markdown("---")
    
    # Display questions
    for i, question in enumerate(questions):
        question_id = f"{unit['topic_name']}_{i}"
        
        with st.expander(
            f"Question {i+1} - {question['difficulty']} Level", 
            expanded=(i == 0)
        ):
            st.markdown(f"**Q: {question['question']}**")
            
            # Show question metadata
            col1, col2, col3 = st.columns(3)
            with col1:
                st.caption(f"📊 Level: {question['topic_level']}")
            with col2:
                st.caption(f"🎯 Type: {question['type']}")
            with col3:
                if question.get('focus_concept'):
                    st.caption(f"🔍 Focus: {question['focus_concept']}")
            
            # Answer input
            answer = st.text_area(
                "Your Answer:",
                key=f"answer_{question_id}",
                height=100,
                placeholder="Type your answer here..."
            )
            
            # Submit button
            if st.button("Submit Answer", key=f"submit_{question_id}"):
                if answer.strip():
                    # Record answer
                    st.session_state.answered_questions[question_id] = {
                        "question": question['question'],
                        "answer": answer,
                        "timestamp": datetime.now().isoformat(),
                        "topic": unit['topic_name']
                    }
                    
                    # Show feedback
                    st.success("✅ Answer recorded! Review the content reference below.")
                    
                    # Update learner profile
                    learner = st.session_state.learner_profile
                    learner.record_attempt(
                        question_id,
                        question['question'],
                        unit['topic_name'],
                        question['difficulty'],
                        question['type'],
                        True,  # Assume correct for now
                        30.0
                    )
                else:
                    st.warning("Please provide an answer before submitting.")
            
            # Show content reference
            if question.get('content_reference'):
                with st.expander("📚 Content Reference"):
                    st.markdown(question['content_reference'][:300] + "...")
            
            # Show key concepts
            if question.get('key_concepts'):
                st.markdown("**Related Concepts:**")
                st.markdown(", ".join(question['key_concepts']))


def render_progress_section():
    """Render learner progress and analytics"""
    st.subheader("📊 Your Learning Progress")
    
    session = st.session_state.deep_dive_session
    learner = st.session_state.learner_profile
    
    if not session:
        st.info("Start a deep-dive session to track your progress.")
        return
    
    # Session statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        topics_completed = len(session.completed_topics)
        st.metric("Topics Completed", topics_completed)
    
    with col2:
        questions_answered = len(st.session_state.answered_questions)
        st.metric("Questions Answered", questions_answered)
    
    with col3:
        mastery = learner.get_mastery_score("Intermediate")
        st.metric("Mastery Score", f"{mastery:.1%}")
    
    with col4:
        current_level = learner.recommend_next_difficulty()
        st.metric("Current Level", current_level)
    
    st.markdown("---")
    
    # Learning path visualization
    if session.completed_topics:
        st.markdown("### 🛤️ Learning Path")
        
        completed = session.completed_topics
        
        # Create a simple progress visualization
        progress_data = []
        for i, topic in enumerate(completed, 1):
            progress_data.append({
                "Step": i,
                "Topic": topic,
                "Status": "✅ Completed"
            })
        
        df = pd.DataFrame(progress_data)
        st.dataframe(df, use_container_width=True)
    
    # Topic performance breakdown
    if learner.topic_performance:
        st.markdown("### 📈 Performance by Topic")
        
        topics = []
        accuracy = []
        
        for topic, perf in learner.topic_performance.items():
            if perf['total'] > 0:
                topics.append(topic)
                accuracy.append(perf['correct'] / perf['total'] * 100)
        
        if topics:
            fig = go.Figure(data=[
                go.Bar(x=topics, y=accuracy, marker_color='lightblue')
            ])
            
            fig.update_layout(
                title="Accuracy by Topic",
                xaxis_title="Topic",
                yaxis_title="Accuracy (%)",
                yaxis_range=[0, 100]
            )
            
            st.plotly_chart(fig, use_container_width=True)


def render_session_summary():
    """Render complete session summary"""
    st.subheader("🎓 Session Summary")
    
    session = st.session_state.deep_dive_session
    
    if not session:
        st.info("No session data available.")
        return
    
    summary = session.get_session_summary()
    
    # Overall statistics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Topics Covered", summary['topics_covered'])
    
    with col2:
        st.metric("Total Questions", summary['total_questions'])
    
    with col3:
        completion_rate = (summary['topics_covered'] / max(len(summary['completion_path']), 1)) * 100
        st.metric("Completion Rate", f"{completion_rate:.0f}%")
    
    # Learning path
    st.markdown("### 📚 Topics Covered")
    
    for i, topic in enumerate(summary['completion_path'], 1):
        st.markdown(f"{i}. {topic}")
    
    # Recommendations
    st.markdown("### 💡 Recommendations")
    
    learner = st.session_state.learner_profile
    recommended_level = learner.recommend_next_difficulty()
    gaps = learner.identify_learning_gaps()
    
    if gaps:
        st.warning(f"**Learning Gaps Identified:** {', '.join(gaps.keys())}")
        st.markdown("Consider reviewing these topics for better understanding.")
    else:
        st.success("**Great job!** You have no significant learning gaps.")
    
    st.info(f"**Recommended Next Level:** {recommended_level}")


def main():
    """Main Streamlit application"""
    st.set_page_config(
        page_title="Deep-Dive Patent Learning",
        page_icon="🎓",
        layout="wide"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    initialize_session_state()
    
    # Header
    st.title("🎓 Deep-Dive Patent Learning System")
    st.markdown("*Progressive topic exploration with adaptive question generation*")
    
    st.markdown("---")
    
    # Main navigation
    if st.session_state.deep_dive_session is None:
        # Topic selection mode
        render_topic_explorer()
    else:
        # Learning mode
        render_learning_unit()
        
        # Sidebar with session info
        with st.sidebar:
            st.header("📝 Session Info")
            
            if st.session_state.current_learning_unit:
                unit = st.session_state.current_learning_unit
                
                st.markdown(f"**Current Topic:**")
                st.markdown(f"*{unit['topic_name']}*")
                st.markdown(f"Level: {unit['topic_level']}")
                
                st.markdown("---")
                
                # Quick stats
                session = st.session_state.deep_dive_session
                st.metric("Topics Completed", len(session.completed_topics))
                st.metric("Questions Answered", len(st.session_state.answered_questions))
                
                st.markdown("---")
                
                if st.button("🏠 Return to Topic Selection", use_container_width=True):
                    st.session_state.deep_dive_session = None
                    st.session_state.current_learning_unit = None
                    st.rerun()


if __name__ == "__main__":
    main()