# Deep-Dive Topic Navigation System
# File: deep_dive_topic_system.py

import json
import os
from typing import Dict, List, Tuple
import numpy as np
from collections import defaultdict

class TopicHierarchy:
    """
    Manages hierarchical topic structure with deep-dive capabilities
    """
    
    def __init__(self):
        self.topic_tree = self._build_comprehensive_topic_tree()
        self.topic_metadata = {}
        self.learning_paths = {}
    
    def _build_comprehensive_topic_tree(self) -> Dict:
        """
        Build a comprehensive hierarchical topic structure
        Each topic has multiple levels of depth
        Content is dynamically loaded per subtopic
        """
        return {
            "Machine Learning System": {
                "level": 0,
                "description": "AI-powered system for patent analysis using ML techniques",
                "content": self._get_content("ml_system_overview"),
                "key_concepts": [
                    "Machine learning fundamentals",
                    "Neural network architectures",
                    "Training and optimization",
                    "Model evaluation"
                ],
                "subtopics": {
                    "Neural Networks": {
                        "level": 1,
                        "description": "Architecture and processing layers for pattern recognition",
                        "prerequisites": [],
                        "difficulty": "Intermediate",
                        "estimated_time": "30 minutes",
                        "content": self._get_content("neural_networks"),
                        "key_concepts": [
                            "Network architecture design",
                            "Forward and backward propagation",
                            "Weight initialization",
                            "Gradient-based optimization"
                        ],
                        "subtopics": {
                            "Network Architecture": {
                                "level": 2,
                                "description": "Structure and design of neural network layers",
                                "content": self._get_content("network_architecture"),
                                "key_concepts": [
                                    "Input/Hidden/Output layers",
                                    "Neurons and activation functions",
                                    "Forward propagation",
                                    "Layer connectivity patterns"
                                ],
                                "subtopics": {
                                    "Activation Functions": {
                                        "level": 3,
                                        "description": "Non-linear transformations in neural networks",
                                        "content": self._get_content("activation_functions"),
                                        "key_concepts": [
                                            "ReLU and variants",
                                            "Sigmoid and Tanh",
                                            "Gradient flow",
                                            "Activation selection criteria"
                                        ]
                                    },
                                    "Layer Types": {
                                        "level": 3,
                                        "description": "Different types of neural network layers",
                                        "content": self._get_content("layer_types"),
                                        "key_concepts": [
                                            "Dense/Fully connected layers",
                                            "Convolutional layers",
                                            "Recurrent layers",
                                            "Attention mechanisms"
                                        ]
                                    }
                                }
                            },
                            "Backpropagation": {
                                "level": 2,
                                "description": "Learning algorithm that adjusts network weights",
                                "content": self._get_content("backpropagation"),
                                "key_concepts": [
                                    "Gradient computation",
                                    "Chain rule",
                                    "Weight updates",
                                    "Optimization algorithms"
                                ],
                                "subtopics": {
                                    "Gradient Descent": {
                                        "level": 3,
                                        "description": "Optimization algorithm for finding minimum loss",
                                        "content": self._get_content("gradient_descent"),
                                        "key_concepts": [
                                            "Loss function minimization",
                                            "Batch vs stochastic vs mini-batch",
                                            "Learning rate tuning",
                                            "Convergence criteria"
                                        ]
                                    },
                                    "Vanishing/Exploding Gradients": {
                                        "level": 3,
                                        "description": "Common training problems in deep networks",
                                        "content": self._get_content("gradient_problems"),
                                        "key_concepts": [
                                            "Gradient magnitude problems",
                                            "Deep network challenges",
                                            "Weight initialization strategies",
                                            "Normalization techniques"
                                        ]
                                    }
                                }
                            }
                        }
                    },
                    "Natural Language Processing": {
                        "level": 1,
                        "description": "Techniques for processing and understanding patent text",
                        "prerequisites": [],
                        "difficulty": "Intermediate",
                        "content": self._get_content("nlp_overview"),
                        "key_concepts": [
                            "Text preprocessing",
                            "Tokenization",
                            "Named entity recognition",
                            "Semantic analysis"
                        ],
                        "subtopics": {
                            "Text Preprocessing": {
                                "level": 2,
                                "description": "Preparing raw text for ML processing",
                                "content": self._get_content("text_preprocessing"),
                                "key_concepts": [
                                    "Tokenization methods",
                                    "Normalization techniques",
                                    "Stopword removal",
                                    "Stemming vs lemmatization"
                                ],
                                "subtopics": {
                                    "Tokenization Strategies": {
                                        "level": 3,
                                        "description": "Different approaches to splitting text",
                                        "content": self._get_content("tokenization"),
                                        "key_concepts": [
                                            "Word vs character vs subword",
                                            "Byte-pair encoding (BPE)",
                                            "Domain-specific tokenization",
                                            "Vocabulary management"
                                        ]
                                    }
                                }
                            },
                            "Named Entity Recognition": {
                                "level": 2,
                                "description": "Identifying technical entities in patent text",
                                "content": self._get_content("ner"),
                                "key_concepts": [
                                    "Entity types in patents",
                                    "Sequence labeling",
                                    "BiLSTM-CRF architecture",
                                    "Transfer learning for NER"
                                ]
                            }
                        }
                    },
                    "Training and Optimization": {
                        "level": 1,
                        "description": "Methods for training ML models effectively",
                        "content": self._get_content("training_overview"),
                        "key_concepts": [
                            "Loss functions",
                            "Optimization algorithms",
                            "Regularization techniques",
                            "Hyperparameter tuning"
                        ],
                        "subtopics": {
                            "Loss Functions": {
                                "level": 2,
                                "description": "Measuring model prediction errors",
                                "content": self._get_content("loss_functions"),
                                "key_concepts": [
                                    "Cross-entropy loss",
                                    "MSE and MAE",
                                    "Loss function selection",
                                    "Custom loss design"
                                ]
                            },
                            "Regularization": {
                                "level": 2,
                                "description": "Preventing overfitting in ML models",
                                "content": self._get_content("regularization"),
                                "key_concepts": [
                                    "L1 vs L2 regularization",
                                    "Dropout technique",
                                    "Early stopping",
                                    "Data augmentation"
                                ]
                            }
                        }
                    }
                }
            },
            "Automated Control System": {
                "level": 0,
                "description": "Real-time system for manufacturing process control",
                "content": self._get_content("control_system_overview"),
                "key_concepts": [
                    "Sensor technology",
                    "Feedback control loops",
                    "Real-time monitoring",
                    "Safety mechanisms"
                ],
                "subtopics": {
                    "Sensor Technology": {
                        "level": 1,
                        "description": "Devices for measuring physical parameters",
                        "content": self._get_content("sensor_technology"),
                        "key_concepts": [
                            "Temperature sensors",
                            "Pressure sensors",
                            "Flow measurement",
                            "Signal conditioning"
                        ],
                        "subtopics": {
                            "Sensor Types": {
                                "level": 2,
                                "description": "Different sensors for various measurements",
                                "content": self._get_content("sensor_types"),
                                "key_concepts": [
                                    "Temperature measurement",
                                    "Pressure sensing",
                                    "Flow measurement",
                                    "Position tracking"
                                ]
                            },
                            "Signal Conditioning": {
                                "level": 2,
                                "description": "Processing raw sensor signals",
                                "content": self._get_content("signal_conditioning"),
                                "key_concepts": [
                                    "Amplification and filtering",
                                    "ADC conversion",
                                    "Calibration procedures",
                                    "Noise reduction"
                                ]
                            }
                        }
                    },
                    "Feedback Control Loops": {
                        "level": 1,
                        "description": "Closed-loop control for process stability",
                        "content": self._get_content("feedback_control"),
                        "key_concepts": [
                            "PID control algorithm",
                            "Setpoint tracking",
                            "Error correction",
                            "System stability"
                        ],
                        "subtopics": {
                            "PID Control": {
                                "level": 2,
                                "description": "Proportional-Integral-Derivative control algorithm",
                                "content": self._get_content("pid_control"),
                                "key_concepts": [
                                    "P, I, D terms",
                                    "Gain tuning",
                                    "Stability analysis",
                                    "Performance metrics"
                                ]
                            },
                            "Advanced Control": {
                                "level": 2,
                                "description": "Sophisticated control strategies",
                                "content": self._get_content("advanced_control"),
                                "key_concepts": [
                                    "Model predictive control",
                                    "Adaptive control",
                                    "Fuzzy logic",
                                    "Learning-based control"
                                ]
                            }
                        }
                    }
                }
            }
        }
    
    def _get_content(self, topic_key: str) -> str:
        """
        Dynamically retrieve content for each topic
        This allows for flexible content management
        """
        content_library = {
            # Machine Learning System - Level 0
            "ml_system_overview": """
                A machine learning system for patent analysis leverages artificial intelligence 
                to automatically process and understand patent documents. The system combines 
                multiple ML techniques including neural networks, natural language processing, 
                and deep learning algorithms to extract meaningful insights from patent text. 
                
                Key capabilities include automated classification, prior art search, novelty 
                detection, and technical feature extraction. The system learns patterns from 
                large datasets of historical patents to improve accuracy over time. Modern ML 
                systems can handle multiple languages, complex technical terminology, and 
                hierarchical patent structures.
                
                Applications span patent prosecution, litigation support, competitive intelligence, 
                and technology trend analysis. The system integrates with patent databases and 
                provides APIs for enterprise deployment.
            """,
            
            # Neural Networks - Level 1
            "neural_networks": """
                Neural networks are the core computational architecture for patent analysis ML 
                systems. They consist of interconnected layers of artificial neurons that process 
                information through weighted connections. Each neuron receives inputs, applies 
                an activation function, and produces outputs that feed into subsequent layers.
                
                For patent analysis, neural networks automatically learn to recognize technical 
                concepts, legal terminology, and structural patterns in patent documents. The 
                input layer receives patent text (usually as word embeddings), hidden layers 
                extract increasingly abstract features, and output layers produce classifications 
                or predictions.
                
                Modern architectures use techniques like batch normalization for training stability, 
                dropout for regularization, and skip connections for gradient flow in deep networks. 
                Pre-trained models like BERT or GPT can be fine-tuned on patent-specific data for 
                improved performance.
            """,
            
            # Network Architecture - Level 2
            "network_architecture": """
                Neural network architecture defines the structure and organization of computational 
                layers. The input layer receives raw patent text data, typically encoded as numerical 
                vectors (embeddings). Hidden layers perform feature extraction and transformation 
                through matrix multiplications and non-linear activations. The output layer produces 
                final predictions or classifications.
                
                Each layer contains multiple neurons (nodes) connected by weighted edges. Modern 
                architectures use skip connections (residual networks) to enable gradient flow in 
                very deep networks. Layer normalization stabilizes training by normalizing activations. 
                Attention mechanisms allow the network to focus on relevant parts of input text.
                
                Design choices include: number of layers (depth), neurons per layer (width), 
                activation functions, connection patterns (dense, convolutional, recurrent), and 
                regularization techniques. Architecture search methods can automatically discover 
                optimal designs for specific patent analysis tasks.
            """,
            
            # Activation Functions - Level 3
            "activation_functions": """
                Activation functions introduce non-linearity into neural networks, enabling them 
                to learn complex patterns. Without activation functions, neural networks would be 
                equivalent to linear regression regardless of depth.
                
                ReLU (Rectified Linear Unit) is the most common: f(x) = max(0, x). It's computationally 
                efficient and helps prevent vanishing gradients. However, ReLU neurons can "die" when 
                weights become negative. Leaky ReLU addresses this: f(x) = x if x > 0, else α*x.
                
                Sigmoid function f(x) = 1/(1+e^-x) squashes values to [0,1], useful for probabilities 
                but suffers from vanishing gradients. Tanh f(x) = (e^x - e^-x)/(e^x + e^-x) centers 
                output around 0, providing stronger gradients than sigmoid.
                
                Modern variants include ELU (Exponential Linear Unit), GELU (Gaussian Error Linear 
                Unit), and Swish (f(x) = x * sigmoid(x)). Selection depends on network depth, task 
                requirements, and empirical performance.
            """,
            
            # Layer Types - Level 3
            "layer_types": """
                Neural networks use various layer types optimized for different data and tasks.
                
                Fully connected (dense) layers connect every neuron to all neurons in the next 
                layer. They learn global patterns but have many parameters. Used typically in 
                final classification layers.
                
                Convolutional layers apply filters (kernels) that scan across input, detecting 
                local patterns. Highly effective for spatial data and can detect patent text 
                features like claim structures or technical terms regardless of position.
                
                Recurrent layers (LSTM, GRU) maintain hidden state across sequence elements, 
                capturing temporal dependencies. Useful for processing patent text sequentially, 
                remembering context from earlier words.
                
                Attention layers compute weighted combinations of inputs, focusing on relevant 
                information. Transformer architectures built entirely from attention layers power 
                models like BERT used in modern patent analysis.
                
                Normalization layers (Batch, Layer, Instance) standardize activations for training 
                stability. Dropout layers randomly disable neurons during training to prevent 
                overfitting.
            """,
            
            # Backpropagation - Level 2
            "backpropagation": """
                Backpropagation is the fundamental algorithm for training neural networks. It 
                computes gradients of the loss function with respect to each network weight, 
                indicating how to adjust weights to reduce prediction error.
                
                The algorithm works backward from output to input layers using the chain rule of 
                calculus. For each layer, it computes how the loss changes with respect to that 
                layer's outputs, then propagates these gradients backward through the activation 
                functions and weight matrices.
                
                The learning rate controls how much weights change based on gradients. Too large 
                causes instability; too small causes slow convergence. Momentum accumulates 
                gradient history for smoother updates. Adam optimizer adaptively adjusts learning 
                rates per parameter based on gradient statistics.
                
                Gradient clipping prevents exploding gradients by capping maximum gradient magnitude. 
                Careful weight initialization (Xavier, He) ensures gradients don't vanish or explode 
                in initial training stages.
            """,
            
            # Gradient Descent - Level 3
            "gradient_descent": """
                Gradient descent is the optimization algorithm that iteratively moves toward the 
                minimum of the loss function. At each step, it calculates the gradient (direction 
                of steepest increase) and moves in the opposite direction.
                
                Batch gradient descent computes gradients using the entire training dataset, 
                providing accurate gradient estimates but slow updates. Stochastic gradient 
                descent (SGD) uses single examples for fast, noisy updates that can escape 
                local minima.
                
                Mini-batch gradient descent balances both approaches, computing gradients on 
                small batches (32-256 examples). This provides reasonably accurate gradients 
                while enabling efficient GPU computation and regular weight updates.
                
                Learning rate scheduling adjusts the learning rate during training. Common 
                strategies: step decay (reduce by factor at intervals), exponential decay 
                (gradually decrease), or cosine annealing (cyclical reductions).
                
                Convergence occurs when gradients approach zero or validation performance 
                plateaus. Early stopping monitors validation loss and halts training when 
                it stops improving, preventing overfitting.
            """,
            
            # Gradient Problems - Level 3
            "gradient_problems": """
                Vanishing gradients occur when gradients become extremely small in early layers 
                of deep networks, preventing effective learning. This happens because gradients 
                are multiplied across layers during backpropagation. With sigmoid/tanh activations 
                whose derivatives are < 1, repeated multiplication causes gradients to decay 
                exponentially with depth.
                
                Solutions include: ReLU activations (derivatives are 0 or 1), careful weight 
                initialization (Xavier for tanh, He for ReLU), batch normalization to stabilize 
                activations, and residual connections allowing gradients to skip layers.
                
                Exploding gradients cause weight updates to become extremely large, destabilizing 
                training. Weights diverge to infinity and loss becomes NaN. Gradient clipping 
                caps maximum gradient norm, preventing explosion while maintaining learning 
                direction.
                
                Batch normalization helps both problems by normalizing layer inputs, keeping 
                activations and gradients in reasonable ranges. Layer normalization works 
                similarly but normalizes across features rather than batch.
            """,
            
            # NLP Overview - Level 1
            "nlp_overview": """
                Natural Language Processing enables machines to understand and process patent 
                text. Patent documents contain complex technical terminology, legal language, 
                and hierarchical structures (abstract, claims, specifications) requiring 
                specialized NLP techniques.
                
                Key NLP components include: tokenization (splitting text into words/subwords), 
                named entity recognition (identifying inventors, companies, technical terms), 
                part-of-speech tagging, dependency parsing for understanding claim structures, 
                and semantic analysis for determining novelty and technical contribution.
                
                Modern patent NLP uses pre-trained language models like PatentBERT or SciBERT, 
                fine-tuned on patent-specific data. These models capture semantic relationships 
                and technical concepts better than traditional bag-of-words approaches.
                
                Applications include automated patent classification (IPC/CPC codes), prior art 
                search, claim analysis, infringement detection, and technology trend analysis. 
                NLP enables processing millions of patents at scale for competitive intelligence 
                and patent portfolio management.
            """,
            
            # Text Preprocessing - Level 2
            "text_preprocessing": """
                Text preprocessing transforms raw patent documents into formats suitable for 
                machine learning. This critical step significantly impacts downstream model 
                performance.
                
                Tokenization splits text into words, subwords, or characters. Patent-specific 
                tokenization preserves technical terms, chemical formulas (H2O), patent numbers 
                (US10,123,456), and hyphenated terms (state-of-the-art). Subword tokenization 
                like BPE handles out-of-vocabulary technical terms.
                
                Normalization includes lowercasing (while preserving acronyms), removing 
                special characters, and standardizing numbers. Stopword removal eliminates 
                common words ("the", "and") but must preserve technical modifiers ("not").
                
                Stemming reduces words to roots (running → run) using rule-based algorithms. 
                Lemmatization uses vocabulary and morphological analysis for more accurate 
                root forms. Patent text often requires domain-specific lemmatization for 
                technical and legal terms.
                
                Claim parsing extracts structured information from patent claims, identifying 
                preambles, transition phrases, and body elements. Citation extraction identifies 
                references to prior art patents.
            """,
            
            # Tokenization - Level 3
            "tokenization": """
                Tokenization is the first step in text processing, splitting documents into 
                manageable units (tokens). The choice of tokenization strategy profoundly 
                affects model performance.
                
                Word-level tokenization splits on whitespace and punctuation, treating each 
                word as a token. Simple but creates large vocabularies and can't handle 
                unseen words (out-of-vocabulary problem).
                
                Character-level tokenization treats each character as a token. No OOV issues 
                and smallest vocabulary, but sequences become very long and models must learn 
                character-to-word relationships.
                
                Subword tokenization (Byte-Pair Encoding, WordPiece, SentencePiece) balances 
                both approaches. Common words are single tokens; rare words split into subwords. 
                This handles OOV terms while maintaining reasonable vocabulary size (30k-50k).
                
                Patent-specific tokenization faces unique challenges: chemical formulas (C6H12O6), 
                patent numbers (US20200123456A1), technical abbreviations (DNA, CRISPR), 
                mathematical expressions, and hyphenated compound terms. Custom tokenizers 
                use regex patterns to preserve these structures intact.
            """,
            
            # NER - Level 2
            "ner": """
                Named Entity Recognition identifies and classifies key entities in patent 
                documents. Patent-specific entities include: inventors, assignees (companies), 
                dates, locations, technical components, chemical compounds, measurements, 
                and references to prior art.
                
                Traditional NER uses sequence labeling: each token receives a label (B-PER, 
                I-PER, B-ORG, O, etc.) using BIO tagging. Machine learning models (BiLSTM-CRF, 
                BERT) learn to predict these labels based on context.
                
                BiLSTM-CRF combines bidirectional LSTMs (capturing left and right context) 
                with CRF layers (enforcing label sequence constraints). BERT-based NER uses 
                pre-trained transformers, adding a classification layer for each token.
                
                Patent NER faces challenges: nested entities (Stanford University Chemistry 
                Department), domain-specific terminology, abbreviations, and ambiguous names. 
                Transfer learning from general NER models provides baseline performance; 
                fine-tuning on patent data improves accuracy.
                
                Applications include automated inventor disambiguation, technology classification, 
                extracting claim elements, and identifying technical features for prior art 
                search.
            """,
            
            # Training Overview - Level 1
            "training_overview": """
                Training machine learning models for patent analysis involves several key 
                components: loss functions (measuring prediction error), optimization algorithms 
                (adjusting model parameters), regularization (preventing overfitting), and 
                hyperparameter tuning (finding optimal configuration).
                
                The training process iterates through the dataset multiple times (epochs), 
                computing predictions, calculating loss, computing gradients via backpropagation, 
                and updating weights using an optimizer. Training continues until validation 
                performance stops improving (early stopping) or a maximum number of epochs.
                
                Key considerations for patent analysis: handling class imbalance (some patent 
                classes are rare), leveraging transfer learning from general language models, 
                domain adaptation to patent terminology, and multi-task learning (simultaneously 
                optimizing for classification, NER, and relation extraction).
                
                Model evaluation uses held-out test data and metrics appropriate for the task: 
                accuracy, precision, recall, F1-score for classification; exact match and F1 
                for NER; BLEU or ROUGE for text generation. Cross-validation ensures robust 
                performance estimates.
            """,
            
            # Loss Functions - Level 2
            "loss_functions": """
                Loss functions quantify the difference between model predictions and true labels, 
                providing the objective for optimization. The choice of loss function depends on 
                the task and data characteristics.
                
                Cross-entropy loss measures the difference between predicted probability 
                distributions and true labels. Binary cross-entropy for two-class problems: 
                -[y*log(p) + (1-y)*log(1-p)]. Categorical cross-entropy for multi-class 
                classification sums across all classes.
                
                Mean Squared Error (MSE) measures average squared differences between predictions 
                and targets: mean((y - ŷ)²). Used for regression tasks. Mean Absolute Error (MAE) 
                uses absolute differences instead, less sensitive to outliers.
                
                For imbalanced patent classification, focal loss down-weights easy examples and 
                focuses learning on difficult cases. Class-weighted cross-entropy assigns higher 
                loss to minority classes.
                
                Custom loss functions can incorporate domain knowledge. For patent prior art 
                search, loss might combine relevance (classification) and ranking (ensuring 
                relevant patents rank higher than irrelevant ones).
            """,
            
            # Regularization - Level 2
            "regularization": """
                Regularization prevents overfitting by constraining model complexity or adding 
                noise during training. Overfitted models memorize training data but generalize 
                poorly to new examples.
                
                L1 regularization (Lasso) adds the sum of absolute weight values to the loss: 
                Loss + λ*Σ|w|. This encourages sparsity - many weights become exactly zero, 
                effectively performing feature selection. Useful when many input features 
                are irrelevant.
                
                L2 regularization (Ridge, weight decay) adds sum of squared weights: 
                Loss + λ*Σw². Encourages small weights without forcing them to zero, leading 
                to more distributed representations. Most common in deep learning.
                
                Dropout randomly disables neurons (sets outputs to 0) during training with 
                probability p (typically 0.5). Forces network to learn redundant representations 
                and prevents co-adaptation of neurons. At test time, all neurons are active.
                
                Early stopping monitors validation loss during training. When validation loss 
                stops improving (patience period), training halts. Prevents overfitting by 
                stopping before the model starts memorizing training noise.
                
                Data augmentation artificially increases training set size by creating modified 
                versions of training examples. For text: synonym replacement, back-translation, 
                or paraphrasing.
            """,
            
            # Control System Overview - Level 0
            "control_system_overview": """
                An automated control system monitors and regulates manufacturing processes in 
                real-time to maintain desired operating conditions. The system integrates sensors, 
                actuators, controllers, and safety mechanisms to optimize production quality, 
                efficiency, and safety.
                
                Sensors continuously measure process parameters like temperature, pressure, flow 
                rate, and position. Controllers compare sensor readings to setpoints and calculate 
                corrective actions. Actuators execute these actions by adjusting valves, motors, 
                or other equipment.
                
                The system operates in closed-loop configuration: sensors provide feedback allowing 
                controllers to continuously adjust outputs based on actual process state. This 
                enables automatic compensation for disturbances and ensures stable operation.
                
                Modern control systems use digital computers and networked architectures, enabling 
                sophisticated algorithms like model predictive control, adaptive control, and 
                machine learning-based optimization. Integration with enterprise systems provides 
                production scheduling, quality management, and predictive maintenance.
            """,
            
            # Sensor Technology - Level 1
            "sensor_technology": """
                Sensors are transducers that convert physical quantities into electrical signals. 
                In manufacturing control systems, sensors provide real-time measurements of 
                process conditions, enabling automated monitoring and control.
                
                Temperature sensors include thermocouples (measuring junction voltage), RTDs 
                (resistance temperature detectors), thermistors, and infrared sensors. Selection 
                depends on temperature range, accuracy requirements, and environment.
                
                Pressure sensors use various principles: piezoelectric (pressure generates charge), 
                piezoresistive (pressure changes resistance), capacitive (pressure changes 
                capacitance), and strain gauge (pressure causes mechanical deformation).
                
                Flow sensors measure fluid flow rates using turbine (mechanical rotation), 
                magnetic (induced voltage in conductive fluids), ultrasonic (acoustic waves), 
                or thermal (heat transfer) principles.
                
                Signal conditioning electronics amplify weak sensor signals, filter noise, 
                linearize non-linear responses, and convert analog signals to digital values 
                for computer processing. Proper calibration ensures measurement accuracy.
            """,
            
            # Sensor Types - Level 2
            "sensor_types": """
                Different sensor technologies suit different measurement requirements based 
                on range, accuracy, response time, and environmental conditions.
                
                Temperature Sensors:
                - Thermocouples: Wide range (-200°C to 2000°C), rugged, self-powered
                - RTDs: High accuracy (±0.1°C), stable, moderate range (-200°C to 850°C)
                - Thermistors: High sensitivity, limited range (-50°C to 150°C)
                - IR sensors: Non-contact, fast response, for moving or dangerous objects
                
                Pressure Sensors:
                - Piezoelectric: Dynamic measurements, high frequency response
                - Piezoresistive: Static and dynamic, good accuracy
                - Capacitive: High sensitivity, used in low pressure applications
                - Strain gauge: Robust, wide range, reliable
                
                Flow Sensors:
                - Turbine: Mechanical, good for clean liquids
                - Magnetic: For conductive fluids, no moving parts
                - Ultrasonic: Non-intrusive, works with dirty fluids
                - Mass flow: Direct mass measurement, temperature compensated
                
                Position Sensors:
                - Encoders: Precise angular/linear position
                - LVDTs: Robust linear position, contactless
                - Proximity sensors: Detect object presence without contact
            """,
            
            # Signal Conditioning - Level 2
            "signal_conditioning": """
                Signal conditioning processes raw sensor outputs to produce clean, accurate 
                signals suitable for control systems. This critical step ensures reliable 
                measurements and effective control.
                
                Amplification increases weak sensor signals (millivolts) to levels compatible 
                with ADC inputs (typically 0-5V or 0-10V). Instrumentation amplifiers provide 
                high gain, high input impedance, and excellent noise rejection.
                
                Filtering removes unwanted noise and interference. Low-pass filters eliminate 
                high-frequency noise while preserving signal information. Notch filters remove 
                specific frequencies (e.g., 60Hz power line interference). Digital filters 
                provide more sophisticated filtering with programmable characteristics.
                
                Linearization corrects non-linear sensor responses. Many sensors (thermocouples, 
                flow meters) have non-linear relationships between physical quantities and 
                electrical outputs. Look-up tables or polynomial equations convert sensor 
                outputs to engineering units.
                
                Analog-to-Digital Conversion (ADC) samples analog signals and produces digital 
                values. Resolution (bits), sampling rate, and conversion time affect measurement 
                quality. Higher resolution provides finer detail; faster sampling captures 
                rapid changes.
                
                Calibration establishes the relationship between sensor output and true values. 
                Multi-point calibration using known references (certified standards) creates 
                calibration curves for accurate measurements.
            """,
            
            # Feedback Control - Level 1
            "feedback_control": """
                Feedback control loops use sensor measurements to automatically adjust process 
                conditions, maintaining desired setpoints despite disturbances. The controller 
                continuously compares actual values (process variables) to desired values 
                (setpoints) and generates control actions to minimize errors.
                
                Basic control loop structure: sensor measures process variable → controller 
                compares to setpoint and calculates error → controller determines corrective 
                action → actuator implements action → process responds → sensor measures new 
                state (loop repeats).
                
                Closed-loop control provides automatic regulation without human intervention. 
                Negative feedback (increasing process variable causes decreasing control action) 
                stabilizes the system. Positive feedback would cause instability.
                
                Control performance metrics include: rise time (how quickly setpoint is reached), 
                overshoot (how much the process exceeds setpoint), settling time (time to reach 
                steady state), and steady-state error (persistent difference from setpoint).
                
                Multiple cascaded loops handle complex processes. Fast inner loops control 
                immediate process variables; slower outer loops control final objectives. 
                This hierarchical structure improves disturbance rejection and stability.
            """,
            
            # PID Control - Level 2
            "pid_control": """
                PID (Proportional-Integral-Derivative) control is the most widely used feedback 
                control algorithm, providing effective regulation for many industrial processes.
                
                Proportional term: u_p = K_p * e(t)
                Output proportional to current error. Larger errors produce stronger corrective 
                actions. K_p gain determines responsiveness. Too low: slow response; too high: 
                oscillations or instability.
                
                Integral term: u_i = K_i * ∫e(t)dt
                Accumulates past errors, eliminating steady-state error. K_i gain determines 
                how aggressively persistent errors are eliminated. Can cause overshoot and 
                oscillation if too high.
                
                Derivative term: u_d = K_d * de(t)/dt
                Responds to rate of error change, providing damping. Anticipates future errors, 
                reducing overshoot. K_d gain must balance noise sensitivity (derivative amplifies 
                noise) with damping effectiveness.
                
                Total control output: u(t) = u_p + u_i + u_d
                
                Tuning PID gains requires balancing competing objectives. Ziegler-Nichols method: 
                increase K_p until oscillation, then set K_i and K_d based on oscillation period. 
                Modern auto-tuning algorithms test system response and calculate optimal gains.
            """,
            
            # Advanced Control - Level 2
            "advanced_control": """
                Advanced control strategies handle complex, non-linear, multi-variable processes 
                that challenge traditional PID control.
                
                Model Predictive Control (MPC) uses process models to predict future behavior 
                over a time horizon. It optimizes control actions to minimize predicted error 
                while respecting constraints (maximum pressures, flow rates, temperatures). 
                MPC handles multiple inputs/outputs, constraints, and optimization objectives 
                simultaneously.
                
                Adaptive Control adjusts controller parameters in real-time based on changing 
                process characteristics. As process dynamics change (due to wear, aging, or 
                operating conditions), the controller adapts to maintain performance. Gain 
                scheduling switches between pre-defined controller settings based on operating 
                point.
                
                Fuzzy Logic Control uses linguistic rules ("if temperature is high and pressure 
                is medium, then reduce flow rate slightly") rather than precise mathematical 
                models. Effective when processes are difficult to model mathematically or when 
                operator expertise can be encoded as rules.
                
                Neural Network Control trains networks to learn optimal control policies from 
                data. Can handle highly non-linear processes without explicit models. Reinforcement 
                learning approaches learn through trial and error, improving performance over time.
            """
        }
        
        return content_library.get(topic_key, "Content not yet available for this topic.")
    
    def get_topic_path(self, topic_path: List[str]) -> Dict:
        """
        Navigate to a specific topic in the hierarchy
        topic_path: List of topic names from root to target
        """
        current = self.topic_tree
        
        for topic_name in topic_path:
            if topic_name in current:
                current = current[topic_name]
            elif "subtopics" in current and topic_name in current["subtopics"]:
                current = current["subtopics"][topic_name]
            else:
                return None
        
        return current
    
    def get_all_subtopics(self, topic_path: List[str]) -> List[str]:
        """Get list of all subtopics for a given topic"""
        topic = self.get_topic_path(topic_path)
        
        if topic and "subtopics" in topic:
            return list(topic["subtopics"].keys())
        
        return []
    
    def get_topic_depth(self, topic_path: List[str]) -> int:
        """Get the depth level of a topic"""
        topic = self.get_topic_path(topic_path)
        return topic.get("level", 0) if topic else 0
    
    def get_learning_sequence(self, topic_path: List[str]) -> List[Dict]:
        """
        Generate optimal learning sequence for deep-diving into a topic
        Returns ordered list of topics to study
        """
        sequence = []
        topic = self.get_topic_path(topic_path)
        
        if not topic:
            return sequence
        
        # Add current topic
        sequence.append({
            "path": topic_path.copy(),
            "name": topic_path[-1] if topic_path else "Root",
            "level": topic.get("level", 0),
            "description": topic.get("description", ""),
            "content": topic.get("content", "")
        })
        
        # Add subtopics recursively
        if "subtopics" in topic:
            for subtopic_name, subtopic_data in topic["subtopics"].items():
                new_path = topic_path + [subtopic_name]
                sub_sequence = self.get_learning_sequence(new_path)
                sequence.extend(sub_sequence)
        
        return sequence
    
    def suggest_next_topic(self, completed_topics: List[str], 
                          current_path: List[str]) -> Dict:
        """
        Suggest next topic based on completed topics and learning progression
        """
        # Get current topic's subtopics
        subtopics = self.get_all_subtopics(current_path)
        
        # Filter out completed subtopics
        available = [st for st in subtopics if st not in completed_topics]
        
        if available:
            # Return first available subtopic (can be made more intelligent)
            next_path = current_path + [available[0]]
            next_topic = self.get_topic_path(next_path)
            
            return {
                "path": next_path,
                "name": available[0],
                "description": next_topic.get("description", ""),
                "level": next_topic.get("level", 0)
            }
        
        # If no subtopics available, suggest moving up or sideways
        return None
    
    def get_prerequisites(self, topic_path: List[str]) -> List[str]:
        """Get prerequisite topics that should be completed first"""
        topic = self.get_topic_path(topic_path)
        
        if topic:
            return topic.get("prerequisites", [])
        
        return []
    
    def export_topic_structure(self, output_file: str):
        """Export complete topic structure to JSON"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.topic_tree, f, indent=2, ensure_ascii=False)


class DeepDiveQuestionGenerator:
    """
    Generates questions specifically for deep-dive learning
    Questions progress from basic understanding to advanced application
    """
    
    def __init__(self, topic_hierarchy: TopicHierarchy):
        self.topic_hierarchy = topic_hierarchy
        
        # Question templates organized by depth level
        self.question_templates = {
            "level_0": {  # Introductory
                "Beginner": [
                    "What is the main purpose of {topic}?",
                    "Why is {topic} important in {parent_topic}?",
                    "What are the key components of {topic}?",
                    "How does {topic} fit into the overall system?"
                ],
                "Intermediate": [
                    "How does {topic} work in practice?",
                    "What are the main features of {topic}?",
                    "Describe the role of {topic} in {parent_topic}."
                ],
                "Advanced": [
                    "Analyze the architecture of {topic}.",
                    "What are the trade-offs in {topic} design?"
                ]
            },
            "level_1": {  # Foundation
                "Beginner": [
                    "Define {concept} in the context of {topic}.",
                    "What does {concept} do?",
                    "List the basic properties of {concept}."
                ],
                "Intermediate": [
                    "Explain how {concept} operates within {topic}.",
                    "Compare {concept} to alternative approaches.",
                    "What are the advantages of using {concept}?"
                ],
                "Advanced": [
                    "Evaluate the effectiveness of {concept}.",
                    "How would you optimize {concept} for {use_case}?"
                ]
            },
            "level_2": {  # Deep understanding
                "Beginner": [
                    "What specific function does {concept} perform?",
                    "How is {concept} implemented?"
                ],
                "Intermediate": [
                    "Analyze the relationship between {concept} and {related_concept}.",
                    "What happens when {concept} fails?",
                    "Explain the process of {concept} step by step."
                ],
                "Advanced": [
                    "Design an improved version of {concept}.",
                    "Synthesize {concept} with modern techniques.",
                    "What research questions remain about {concept}?"
                ]
            },
            "level_3": {  # Expert level
                "Beginner": [
                    "Describe the specific details of {concept}.",
                    "What makes {concept} unique?"
                ],
                "Intermediate": [
                    "How does {concept} interact with other system components?",
                    "Troubleshoot a scenario where {concept} underperforms."
                ],
                "Advanced": [
                    "Propose novel applications of {concept}.",
                    "Critically evaluate current limitations of {concept}.",
                    "Design experiments to validate {concept} improvements."
                ]
            }
        }
    
    def generate_deep_dive_questions(self, topic_path: List[str], 
                                     difficulty: str = "Intermediate",
                                     num_questions: int = 5) -> List[Dict]:
        """
        Generate questions for deep-dive learning on a specific topic
        """
        questions = []
        topic = self.topic_hierarchy.get_topic_path(topic_path)
        
        if not topic:
            return questions
        
        topic_name = topic_path[-1] if topic_path else "Root"
        parent_topic = topic_path[-2] if len(topic_path) > 1 else "System"
        level = topic.get("level", 0)
        key_concepts = topic.get("key_concepts", [])
        
        # Select appropriate templates based on level
        level_key = f"level_{min(level, 3)}"
        templates = self.question_templates.get(level_key, {}).get(difficulty, [])
        
        if not templates:
            return questions
        
        # Generate questions from templates
        for i in range(min(num_questions, len(templates))):
            template = templates[i]
            
            # Fill in template variables
            question_text = template.format(
                topic=topic_name,
                parent_topic=parent_topic,
                concept=key_concepts[0] if key_concepts else topic_name,
                related_concept=key_concepts[1] if len(key_concepts) > 1 else "related concepts",
                use_case="patent analysis"
            )
            
            questions.append({
                "question": question_text,
                "topic_path": topic_path.copy(),
                "topic_level": level,
                "difficulty": difficulty,
                "type": "deep_dive",
                "key_concepts": key_concepts,
                "content_reference": topic.get("content", "")
            })
        
        # Add concept-specific questions
        if key_concepts:
            for concept in key_concepts[:2]:  # Focus on top 2 concepts
                concept_question = f"Explain {concept} and its significance in {topic_name}."
                questions.append({
                    "question": concept_question,
                    "topic_path": topic_path.copy(),
                    "topic_level": level,
                    "difficulty": difficulty,
                    "type": "concept_focused",
                    "focus_concept": concept,
                    "content_reference": topic.get("content", "")
                })
        
        return questions[:num_questions]


class DeepDiveLearningSession:
    """
    Manages a complete deep-dive learning session
    Guides learner through progressive topic exploration
    """
    
    def __init__(self, topic_hierarchy: TopicHierarchy):
        self.topic_hierarchy = topic_hierarchy
        self.question_generator = DeepDiveQuestionGenerator(topic_hierarchy)
        self.completed_topics = []
        self.current_path = []
        self.session_data = {
            "start_time": None,
            "topics_covered": [],
            "questions_answered": [],
            "performance_by_level": defaultdict(lambda: {"correct": 0, "total": 0})
        }
    
    def start_session(self, initial_topic_path: List[str]):
        """Start a deep-dive session on a specific topic"""
        self.current_path = initial_topic_path
        self.session_data["start_time"] = "now"
        
        return {
            "message": f"Starting deep-dive session on: {' -> '.join(initial_topic_path)}",
            "learning_sequence": self.topic_hierarchy.get_learning_sequence(initial_topic_path)
        }
    
    def get_next_learning_unit(self) -> Dict:
        """
        Get the next topic and questions for deep-dive learning
        """
        # Check if current topic has unexplored subtopics
        subtopics = self.topic_hierarchy.get_all_subtopics(self.current_path)
        unvisited = [st for st in subtopics if st not in self.completed_topics]
        
        if unvisited:
            # Dive deeper into first unvisited subtopic
            next_path = self.current_path + [unvisited[0]]
        else:
            # Current topic fully explored, move to next in sequence
            next_topic = self.topic_hierarchy.suggest_next_topic(
                self.completed_topics, 
                self.current_path[:-1] if len(self.current_path) > 1 else []
            )
            
            if next_topic:
                next_path = next_topic["path"]
            else:
                return {"completed": True, "message": "Deep-dive session completed!"}
        
        # Get topic content
        topic = self.topic_hierarchy.get_topic_path(next_path)
        
        # Generate questions for this topic
        questions = self.question_generator.generate_deep_dive_questions(
            next_path, 
            difficulty="Intermediate",
            num_questions=5
        )
        
        return {
            "topic_path": next_path,
            "topic_name": next_path[-1],
            "topic_level": topic.get("level", 0),
            "description": topic.get("description", ""),
            "content": topic.get("content", ""),
            "key_concepts": topic.get("key_concepts", []),
            "questions": questions,
            "completed": False
        }
    
    def complete_topic(self, topic_name: str, performance: Dict):
        """Mark a topic as completed and record performance"""
        self.completed_topics.append(topic_name)
        self.session_data["topics_covered"].append({
            "topic": topic_name,
            "performance": performance
        })
    
    def get_session_summary(self) -> Dict:
        """Get summary of the deep-dive learning session"""
        return {
            "topics_covered": len(self.session_data["topics_covered"]),
            "total_questions": len(self.session_data["questions_answered"]),
            "completion_path": self.completed_topics,
            "performance": self.session_data["performance_by_level"]
        }


# Example usage and testing
if __name__ == "__main__":
    print("=== Deep-Dive Topic Navigation System ===\n")
    
    # Initialize system
    hierarchy = TopicHierarchy()
    question_gen = DeepDiveQuestionGenerator(hierarchy)
    session = DeepDiveLearningSession(hierarchy)
    
    # Example 1: Explore topic structure
    print("1. Topic Structure:")
    main_topics = list(hierarchy.topic_tree.keys())
    print(f"   Main Topics: {main_topics}\n")
    
    # Example 2: Deep-dive into Neural Networks
    print("2. Deep-Dive Learning Sequence for Neural Networks:")
    path = ["Machine Learning System", "Neural Networks"]
    sequence = hierarchy.get_learning_sequence(path)
    
    for item in sequence[:5]:  # Show first 5
        print(f"   Level {item['level']}: {item['name']}")
        print(f"      {item['description'][:80]}...")
    print()
    
    # Example 3: Generate deep-dive questions
    print("3. Deep-Dive Questions for 'Backpropagation':")
    path = ["Machine Learning System", "Neural Networks", "Backpropagation"]
    questions = question_gen.generate_deep_dive_questions(path, "Intermediate", 3)
    
    for i, q in enumerate(questions, 1):
        print(f"   Q{i}: {q['question']}")
        print(f"       Level: {q['topic_level']}, Type: {q['type']}")
    print()
    
    # Example 4: Start a deep-dive session
    print("4. Starting Deep-Dive Session:")
    session_start = session.start_session(["Machine Learning System", "Neural Networks"])
    print(f"   {session_start['message']}")
    print(f"   Total learning units: {len(session_start['learning_sequence'])}")
    print()
    
    # Example 5: Get next learning unit
    print("5. Next Learning Unit:")
    next_unit = session.get_next_learning_unit()
    print(f"   Topic: {next_unit['topic_name']}")
    print(f"   Level: {next_unit['topic_level']}")
    print(f"   Description: {next_unit['description']}")
    print(f"   Questions generated: {len(next_unit['questions'])}")
    
    # Example 6: Test dynamic content
    print("\n6. Testing Dynamic Content:")
    test_topics = [
        ["Machine Learning System", "Neural Networks", "Network Architecture"],
        ["Machine Learning System", "Neural Networks", "Backpropagation"],
        ["Automated Control System", "Sensor Technology", "Sensor Types"]
    ]
    
    for topic_path in test_topics:
        topic = hierarchy.get_topic_path(topic_path)
        content = topic.get('content', 'No content')
        print(f"   {topic_path[-1]}: {content[:60]}...")
    
    print("\n=== System Ready for Deep-Dive Learning ===")