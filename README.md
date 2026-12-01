# Fraud Transaction Detection System

A multi-module fraud detection and risk scoring system built on the PaySim dataset. This system evaluates transactions across four independent analytical dimensions and combines them into an explainable 0–100 risk score in a dashboard.

## Architecture & Core Modules
1. **Processing Data (`src/processingdata/`)**: Data validation, leakage prevention and shared feature engineering.
2. **Graph-Based Detection (`src/graph/`)**: Directed transaction network modeling, DFS traversal and suspicious cycle detection using `NetworkX`.
3. **Machine Learning (`src/ml/`)**: Supervised fraud probability estimation using Logistic Regression and Random Forest with chronological splitting and class imbalance handling.
4. **Bayesian Network (`src/bayesian/`)**: Probabilistic inference and Conditional Probability Tables using `pgmpy`.
5. **Temporal Behaviour Analysis (`src/temporal/`)**: Rolling window statistical anomaly detection (Z-score) and Markov Chain state transition modeling.
6. **Central Risk Aggregation (`src/aggregation/`)**: Weighted risk scoring engine with missing-evidence normalization with explanations.
7. **Interactive Dashboard (`dashboard/`)**: End-to-end transaction monitoring and module inspection interface built with `Streamlit`.

## Setup Instructions
1. Clone the repository:
   ```bash
   git clone https://github.com/Mubin-0xC7DFC8C3C4/fraud-transaction-detection.git
   cd Fraud-Transaction-Detection

2. Create and activate a virtual environment:
    ```bash
    python -m venv venv
    venv\Scripts\activate

3. Install dependencies:
    ```bash
    pip install -r requirements.txt

4. Place the PaySim CSV dataset inside data/raw/ and run the Streamlit dashboard:
    ```bash
    streamlit run dashboard/app.py

## Virtual Environment Setup & Library Installation
Run the following command in a Git Bash terminal and install different Python environment & package:  
        ```bash
        python -m venv venv
        ```

# Activate in Git Bash:
    
        ```bash
        source venv/Scripts/activate
        ```

# Install all libraries:
    
        ```bash
        pip install -r requirements.txt
        ```
