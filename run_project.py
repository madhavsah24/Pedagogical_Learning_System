#!/usr/bin/env python3
"""
Cleaned execution script for Patent Question Generator project
File: run_project.py
"""

import os
import sys
import subprocess
import argparse
from datetime import datetime

class ProjectExecutor:
    """Clean project executor"""
    
    def __init__(self):
        self.project_dir = os.getcwd()
        self.data_dir = "data"
        self.results_dir = "results"
        self.logs_dir = "logs"
        self.learner_profiles_dir = "learner_profiles"
        
        for dir_name in [self.data_dir, self.results_dir, self.logs_dir, 
                        self.learner_profiles_dir]:
            os.makedirs(dir_name, exist_ok=True)
        
        self.log_file = os.path.join(self.logs_dir, 
                                    f"project_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    def log(self, message, level="INFO"):
        """Log message to console and file"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {level}: {message}"
        print(log_message)
        
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(log_message + "\n")
    
    def check_dependencies(self):
        """Check if required dependencies are installed"""
        self.log("Checking dependencies...")
        
        required_packages = [
            'torch', 'transformers', 'nltk', 'sklearn', 'numpy', 'pandas',
            'sentence_transformers', 'streamlit', 'plotly', 'networkx'
        ]
        
        missing_packages = []
        
        for package in required_packages:
            try:
                __import__(package)
                self.log(f"✓ {package} found", "DEBUG")
            except ImportError:
                missing_packages.append(package)
                self.log(f"✗ {package} missing", "WARNING")
        
        if missing_packages:
            self.log(f"Missing: {missing_packages}", "ERROR")
            self.log("Install with: pip install -r requirements.txt", "ERROR")
            return False
        
        self.log("All dependencies satisfied ✓")
        return True
    
    def run_week1(self):
        """Execute Week 1: Data Collection"""
        self.log("=" * 60)
        self.log("WEEK 1: Data Collection and Preprocessing")
        self.log("=" * 60)

        try:
            from data_collection import create_complete_dataset
            
            self.log("Creating dataset...")
            success = create_complete_dataset()
            
            if success:
                self.log("Week 1 completed: 100 patents with seed questions")
                return True
            else:
                self.log("Week 1 failed", "ERROR")
                return False

        except Exception as e:
            self.log(f"Week 1 failed: {str(e)}", "ERROR")
            return False
    
    def run_week2(self):
        """Execute Week 2: Adaptive Model"""
        self.log("=" * 60)
        self.log("WEEK 2: Adaptive Pedagogical Model")
        self.log("=" * 60)
        
        try:
            from adaptive_pedagogical_model import (
                NovelAdaptivePedagogicalModel,
                TextComplexityAnalyzer
            )
            
            self.log("Initializing complexity analyzer...")
            analyzer = TextComplexityAnalyzer()
            
            sample_text = "A machine learning system for patent analysis."
            complexity = analyzer.calculate_complexity_score(sample_text)
            self.log(f"Sample complexity: {complexity:.2f}")
            
            self.log("Loading adaptive model...")
            model = NovelAdaptivePedagogicalModel()
            self.log("Adaptive model ready")
            
            self.log("Week 2 completed")
            return True
            
        except Exception as e:
            self.log(f"Week 2 failed: {str(e)}", "ERROR")
            return False
    
    def run_week3(self):
        """Execute Week 3: Pedagogical Alignment"""
        self.log("=" * 60)
        self.log("WEEK 3: Pedagogical Question Pipeline")
        self.log("=" * 60)
        
        try:
            from pedagogical_alignment import PedagogicalQuestionPipeline
            
            self.log("Testing pedagogical pipeline...")
            pipeline = PedagogicalQuestionPipeline()
            
            sample_text = "A patent system that analyzes documents."
            questions = pipeline.generate_pedagogical_questions(sample_text)
            
            self.log(f"Generated {len(questions)} pedagogical questions")
            self.log("Week 3 completed")
            return True
            
        except Exception as e:
            self.log(f"Week 3 failed: {str(e)}", "ERROR")
            return False
    
    def run_week4(self):
        """Execute Week 4: Learner Modeling"""
        self.log("=" * 60)
        self.log("WEEK 4: Learner Modeling and Personalization")
        self.log("=" * 60)
        
        try:
            from learner_modeling import (
                LearnerProfile,
                PersonalizedPedagogicalPipeline
            )
            
            self.log("Creating learner profiles...")
            learner = LearnerProfile("learner_001")
            
            learner.record_attempt(
                "q1", "What is a patent?", "patent_basics",
                "Beginner", "multiple_choice", True, 15.0
            )
            
            self.log(f"Learner mastery: {learner.get_mastery_score('Beginner'):.2f}")
            self.log("Week 4 completed")
            
            self.log("\nTo launch demo:")
            self.log("  streamlit run personalized_learning_demo.py")
            
            return True
            
        except Exception as e:
            self.log(f"Week 4 failed: {str(e)}", "ERROR")
            return False
    
    def run_week5(self):
        """Execute Week 5: Novel Features"""
        self.log("=" * 60)
        self.log("WEEK 5: Novel Features (Simplified)")
        self.log("=" * 60)
        
        try:
            from novel_features_enhancement import SimplifiedNovelSystem
            
            self.log("Initializing 5 core novel features:")
            self.log("  - Multi-Modal Learning")
            self.log("  - Contrastive Quality Learning")
            self.log("  - Meta-Learning (MAML)")
            self.log("  - Cognitive State Tracking")
            self.log("  - Knowledge Graphs")
            
            system = SimplifiedNovelSystem()
            
            self.log("Week 5 completed")
            return True
            
        except Exception as e:
            self.log(f"Week 5 failed: {str(e)}", "ERROR")
            return False
    
    def run_week6(self):
        """Execute Week 6: Deep-Dive System"""
        self.log("=" * 60)
        self.log("WEEK 6: Deep-Dive Topic Navigation")
        self.log("=" * 60)
        
        try:
            from deep_dive_topic_system import TopicHierarchy
            
            self.log("Initializing topic hierarchy...")
            hierarchy = TopicHierarchy()
            
            main_topics = list(hierarchy.topic_tree.keys())
            self.log(f"Loaded {len(main_topics)} main topics")
            
            path = ["Machine Learning System", "Neural Networks"]
            sequence = hierarchy.get_learning_sequence(path)
            self.log(f"Sample path has {len(sequence)} learning steps")
            
            self.log("\nTo launch deep-dive interface:")
            self.log("  streamlit run deep_dive_learning_interface.py")
            
            self.log("Week 6 completed")
            return True
            
        except Exception as e:
            self.log(f"Week 6 failed: {str(e)}", "ERROR")
            return False
    
    def run_complete_project(self):
        """Run complete project"""
        self.log("=" * 60)
        self.log("PATENT QUESTION GENERATOR - COMPLETE EXECUTION")
        self.log("=" * 60)
        
        if not self.check_dependencies():
            self.log("Dependency check failed", "ERROR")
            return False
        
        weeks = [
            ("Week 1: Data Collection", self.run_week1),
            ("Week 2: Adaptive Model", self.run_week2),
            ("Week 3: Pedagogical Alignment", self.run_week3),
            ("Week 4: Learner Modeling", self.run_week4),
            ("Week 5: Novel Features", self.run_week5),
            ("Week 6: Deep-Dive System", self.run_week6)
        ]
        
        for week_name, week_function in weeks:
            self.log(f"\nStarting {week_name}...")
            success = week_function()
            
            if success:
                self.log(f"{week_name} completed ✓")
            else:
                self.log(f"{week_name} failed ✗", "ERROR")
                return False
        
        self.log("\n" + "=" * 60)
        self.log("PROJECT COMPLETED SUCCESSFULLY!")
        self.log("=" * 60)
        
        self.log("\n📊 DELIVERABLES:")
        self.log("✓ Dataset: 100 patents with questions")
        self.log("✓ Adaptive Model: Text complexity analysis")
        self.log("✓ Question Pipeline: Difficulty-aware generation")
        self.log("✓ Learner Modeling: Personalization engine")
        self.log("✓ Novel Features: 5 cutting-edge innovations")
        self.log("✓ Deep-Dive: Hierarchical topic navigation")
        
        self.log("\n🚀 LAUNCH INTERFACES:")
        self.log("1. Main Demo: streamlit run personalized_learning_demo.py")
        self.log("2. Deep-Dive: streamlit run deep_dive_learning_interface.py")
        
        return True

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Patent Question Generator - Cleaned Version"
    )
    parser.add_argument('--week', type=int, choices=[1, 2, 3, 4, 5, 6],
                       help="Run specific week (1-6)")
    parser.add_argument('--demo', action='store_true',
                       help="Launch main demo interface")
    parser.add_argument('--deep-dive', action='store_true',
                       help="Launch deep-dive interface")
    parser.add_argument('--check', action='store_true',
                       help="Check dependencies only")
    
    args = parser.parse_args()
    
    executor = ProjectExecutor()
    
    if args.check:
        executor.check_dependencies()
        return
    
    if args.demo:
        print("Launching Main Demo...")
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            "personalized_learning_demo.py"
        ])
        return
    
    if args.deep_dive:
        print("Launching Deep-Dive Interface...")
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            "deep_dive_learning_interface.py"
        ])
        return
    
    if args.week:
        week_functions = {
            1: executor.run_week1,
            2: executor.run_week2,
            3: executor.run_week3,
            4: executor.run_week4,
            5: executor.run_week5,
            6: executor.run_week6
        }
        
        success = week_functions[args.week]()
        if not success:
            sys.exit(1)
    else:
        success = executor.run_complete_project()
        if not success:
            sys.exit(1)

if __name__ == "__main__":
    main()