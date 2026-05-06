

Hybrid Intelligent Spam Analysis Module (v2.0)

🔷 Project Overview
This project is an advanced, multi-layered spam detection system that moves beyond simple keyword matching. It implements a Hybrid Intelligent Architecture that combines soft computing (Fuzzy Logic), deep learning (Neural Networks), and evolutionary computing (Genetic Algorithms) to handle the vagueness and uncertainty of real-world SMS data.  

🔥 Satisfied Course Outcomes (COs)
C332-3.1 & 3.2 (Fuzzy Logic & Uncertainty): Uses a fuzzy inference engine to model the "vagueness" of suspicious messages. It calculates a risk score based on overlapping triggers like symbol density and capitalization.  

C332-3.3 (Neural Networks): Implements an MLPClassifier (Multi-Layer Perceptron) to learn complex, non-linear patterns within message structures that traditional algorithms might miss.  

C332-3.4 (Optimization): Employs a Genetic Algorithm (GA) to perform "Survival of the Fittest" on model weights. The GA evolves over 20 generations to find the optimal balance for the ensemble.  

C332-3.5 (Probabilistic Reasoning): Integrates Naive Bayes to provide a statistical baseline, which is then compared and fused with the other models for a robust final decision.  

🛠️ Implementation Logic
Preprocessing: Cleans text and handles URLs.  

Feature Extraction: Extracts keywords, symbol counts, and capital letter density.  

Fuzzy Layer: Handles ambiguity by assigning a membership-based "uncertainty score".  

Parallel Processing: The message is analyzed simultaneously by Logistic Regression, a Neural Network, and Naive Bayes.  

GA Optimization: The system applies Genetic Algorithm-tuned weights to combine the outputs.  

Final Output: Provides a classification, a confidence percentage, and the specific model contribution breakdown.  

🚀 Setup Instructions
Dataset: Ensure spam.csv (SMS Spam Collection) is placed in the same directory as the script.  

Dependencies: Install the required libraries via terminal:

Bash
pip install numpy pandas scikit-fuzzy scikit-learn
Execution: Run the hybrid module:

Bash
python3 hybrid_spam_system.py
