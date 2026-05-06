import numpy as np
import pandas as pd
import re
import skfuzzy as fuzz
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report
import warnings

warnings.filterwarnings("ignore")

# --- [C332-3.1 & 3.2] ENHANCED PREPROCESSING & FUZZY LOGIC ---
def preprocess_text(text):
    clean = text.lower()
    clean = re.sub(r"http\S+", "", clean)
    # Keeping some symbols for feature extraction before stripping
    return clean

def extract_advanced_features(text):
    words = text.split()
    spam_keywords = ['free', 'win', 'offer', 'money', 'urgent', 'cash', 'winner', 'click', 'prize', 'claim']
    
    # New features for C332-3.2
    return {
        'spam_words': sum(word in spam_keywords for word in words),
        'length': len(text),
        'capitals': sum(1 for c in text if c.isupper()),
        'symbols': len(re.findall(r'[!@#$%^&*]', text)),
        'has_number': 1 if any(char.isdigit() for char in text) else 0
    }

def fuzzy_uncertainty_module(features):
    """
    Handles vagueness and ambiguity (C332-3.1)
    """
    # Universe for spam score (0-10)
    x_range = np.arange(0, 11, 1)
    
    # Membership Functions
    low = fuzz.trimf(x_range, [0, 0, 5])
    medium = fuzz.trimf(x_range, [2, 5, 8])
    high = fuzz.trimf(x_range, [5, 10, 10])
    
    # Input calculation based on multiple ambiguous triggers
    # Combining caps, symbols, and keywords into a single uncertainty index
    input_val = min(features['spam_words'] * 2 + (features['symbols'] * 1.5) + (features['capitals'] * 0.5), 10)
    
    # Fuzzification
    m_low = fuzz.interp_membership(x_range, low, input_val)
    m_med = fuzz.interp_membership(x_range, medium, input_val)
    m_high = fuzz.interp_membership(x_range, high, input_val)
    
    # Rule Base (Inference)
    # If High -> Score 0.9 | If Medium -> Score 0.5 | If Low -> Score 0.1
    fuzzy_score = (m_high * 0.9) + (m_med * 0.5) + (m_low * 0.1)
    return fuzzy_score

def build_hybrid_vector(text):
    f = extract_advanced_features(text)
    f_score = fuzzy_uncertainty_module(f)
    # Vector: Fuzzy Score, Length, Caps, Symbols, Has_Number
    return [f_score, f['length'], f['capitals'], f['symbols'], f['has_number']]

# --- [C332-3.4] OPTIMIZATION: GENETIC ALGORITHM (GA) ---
def run_genetic_algorithm(models, X_val, y_val, generations=20):
    """
    Optimizes the ensemble weights of LR, MLP, and NB
    """
    print("Running Genetic Algorithm to optimize model weights...")
    population_size = 50
    # Initial Population: Random weights that sum to 1
    population = np.random.dirichlet(np.ones(3), size=population_size)
    
    for gen in range(generations):
        scores = []
        for weights in population:
            # Combined Probability Reasoning
            final_p = (models['LR'].predict_proba(X_val)[:, 1] * weights[0] +
                       models['MLP'].predict_proba(X_val)[:, 1] * weights[1] +
                       models['NB'].predict_proba(X_val)[:, 1] * weights[2])
            acc = accuracy_score(y_val, (final_p > 0.5).astype(int))
            scores.append(acc)
            
        # Selection: Pick best performers
        best_indices = np.argsort(scores)[-10:]
        parents = population[best_indices]
        
        # Crossover & Mutation: Create next generation
        new_pop = []
        for _ in range(population_size):
            p1, p2 = parents[np.random.randint(0, 10)], parents[np.random.randint(0, 10)]
            child = (p1 + p2) / 2 # Simple Crossover
            child += np.random.normal(0, 0.05, 3) # Mutation
            child = np.abs(child) / np.sum(np.abs(child)) # Re-normalize
            new_pop.append(child)
        population = np.array(new_pop)
        
    return population[np.argmax(scores)]

# --- SYSTEM INTEGRATION ---
def train_hybrid_system(data_path):
    print("--- Initializing Hybrid Intelligent Spam Analysis Module ---")
    df = pd.read_csv(data_path, encoding='latin-1')[['v1', 'v2']]
    df.columns = ['label', 'text']
    
    print("Phase 1: Feature Extraction & Fuzzy Modeling...")
    X = np.array([build_hybrid_vector(t) for t in df['text']])
    y = (df['label'] == 'spam').astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=42)

    # Parallel Model Training
    print("Phase 2: Training Parallel Models (LR, MLP, NB)...")
    lr = LogisticRegression().fit(X_train, y_train)
    # [C332-3.3] Neural Network
    mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=500).fit(X_train, y_train)
    # [C332-3.5] Probabilistic Reasoning
    nb = GaussianNB().fit(X_train, y_train)
    
    models = {'LR': lr, 'MLP': mlp, 'NB': nb}
    
    # Phase 3: GA Optimization
    best_weights = run_genetic_algorithm(models, X_val, y_val)
    
    return models, best_weights, X_test, y_test

def run_realtime_ui(models, weights):
    print("\n" + "="*45)
    print("   HYBRID INTELLIGENT SPAM ANALYZER (v2.0)  ")
    print("="*45)
    while True:
        msg = input("\nEnter message to analyze (or 'exit' to quit): ")
        if msg.lower() == 'exit': break
        
        vec = [build_hybrid_vector(msg)]
        
        # Collect Model Predictions
        p_lr = models['LR'].predict_proba(vec)[0, 1]
        p_mlp = models['MLP'].predict_proba(vec)[0, 1]
        p_nb = models['NB'].predict_proba(vec)[0, 1]
        
        # Optimized Ensemble Decision
        final_prob = (p_lr * weights[0]) + (p_mlp * weights[1]) + (p_nb * weights[2])
        label = "SPAM DETECTED" if final_prob > 0.5 else "LEGITIMATE (HAM)"
        
        print(f"\n[RESULTS]")
        print(f"Classification: {label}")
        print(f"Confidence Score: {final_prob:.2%}")
        print(f"Model Contributions: LR({weights[0]:.2f}), MLP({weights[1]:.2f}), NB({weights[2]:.2f})")

if __name__ == "__main__":
    # Ensure spam.csv is in the folder
    m, w, xt, yt = train_hybrid_system('spam.csv')
    run_realtime_ui(m, w)