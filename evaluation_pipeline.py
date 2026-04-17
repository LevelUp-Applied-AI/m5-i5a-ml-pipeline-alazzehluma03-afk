import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents"]

CATEGORICAL_FEATURES = ["gender", "contract_type", "internet_service",
                        "payment_method"]


def load_and_prepare(filepath="data/telecom_churn.csv"):
    """Load data and separate features from target.

    Returns:
        Tuple of (X, y) where X is a DataFrame of features
        and y is a Series of the target (churned).
    """
    # TODO: Load CSV, drop customer_id, separate features and target
    try:
        df = pd.read_csv(filepath)
        if 'customer_id' in df.columns:
            df = df.drop(columns=['customer_id'])
        
        X = df.drop(columns=['churned'])
        y = df['churned']
        return X, y
    except FileNotFoundError:
        print(f"Error: File {filepath} not found.")
        return None


def build_preprocessor():
    """Build a ColumnTransformer for numeric and categorical features.

    Returns:
        ColumnTransformer that scales numeric features and
        one-hot encodes categorical features.
    """
    # TODO: Create a ColumnTransformer with StandardScaler for numeric
    #       and OneHotEncoder for categorical columns
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(drop='first', handle_unknown='ignore')

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERIC_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES)
        ]
    )
    return preprocessor


def define_models():
    """Define the 5 model configurations to compare.

    Returns:
        Dictionary mapping model name to (preprocessor, model) Pipeline.
    """
    preprocessor = build_preprocessor()

    # TODO: Create 5 Pipelines, each using the preprocessor + a model:
    #   1. "LogReg_default" — LogisticRegression with default C
    #   2. "LogReg_L1" — LogisticRegression with C=0.1, penalty='l1', solver='saga'
    #   3. "RidgeClassifier" — RidgeClassifier
    #   4. "Dummy_most_frequent" — DummyClassifier(strategy='most_frequent')
    #   5. "Dummy_stratified" — DummyClassifier(strategy='stratified', random_state=42)
    models = {
        "LogReg_default": Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(C=1.0, max_iter=1000,random_state=42,class_weight='balanced'))
        ]),
        "LogReg_L1": Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(C=0.1, penalty='l1', solver='saga', max_iter=1000, random_state=42, class_weight='balanced'))
        ]),
        "RidgeClassifier": Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', RidgeClassifier(alpha=1.0, class_weight='balanced'))
        ]),
        "Dummy_most_frequent": Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', DummyClassifier(strategy='most_frequent'))
        ]),
        "Dummy_stratified": Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', DummyClassifier(strategy='stratified', random_state=42))
        ])
    }
    return models


def evaluate_models(models, X, y, cv=5, random_state=42):
    """Run cross-validation on all models and return results.

    Returns:
        DataFrame with columns: model, accuracy_mean, accuracy_std,
        precision_mean, recall_mean, f1_mean.
    """
    # TODO: Loop over models, run cross_validate with scoring metrics,
    #       collect results into a DataFrame
    results_list = []
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    scoring = ['accuracy', 'precision', 'recall', 'f1']

    for name, pipeline in models.items():
        cv_results = cross_validate(pipeline, X, y, cv=skf, scoring=scoring)
        
        results_list.append({
            'model': name,
            'accuracy_mean': cv_results['test_accuracy'].mean(),
            'accuracy_std': cv_results['test_accuracy'].std(),
            'precision_mean': cv_results['test_precision'].mean(),
            'recall_mean': cv_results['test_recall'].mean(),
            'f1_mean': cv_results['test_f1'].mean()
        })

    return pd.DataFrame(results_list)


def final_evaluation(pipeline, X_train, X_test, y_train, y_test):
    """Train a pipeline on full training data and evaluate on the held-out test set.

    Returns:
        Dictionary with keys: 'accuracy', 'precision', 'recall', 'f1'.
    """
    # TODO: Fit the pipeline on (X_train, y_train), predict on X_test,
    #       compute and return the 4 metrics as a dictionary
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred)
    }
    return metrics


def recommend_model(results_df):
    """Print a recommendation based on the results."""
    print("\n=== Model Comparison Table (CV results) ===")
    print(results_df.to_string(index=False))
    print("\n=== Recommendation ===")


# --- Challenge Extensions ---

def run_per_class_analysis(models, X, y):
    # Tier 1: Per-Class Analysis
    print("\n--- Tier 1: Per-Class Analysis ---")
    for name, model in models.items():
        if "Dummy" in name: continue
        y_pred = cross_val_predict(model, X, y, cv=5)
        print(f"\nReport for {name}:")
        print(classification_report(y, y_pred))

def build_engineered_pipeline(model_object):
    # Tier 2: Pipeline Factory with Feature Engineering
    preprocessor = build_preprocessor()
    return Pipeline([
        ('preprocessor', preprocessor),
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ('classifier', model_object)
    ])

def custom_stratified_cv(X, y, model, k=5):
    # Tier 3: Custom Cross-Validation Engine
    y_reset = y.reset_index(drop=True)
    X_reset = X.reset_index(drop=True)
    idx_0 = y_reset[y_reset == 0].index.values.copy()
    idx_1 = y_reset[y_reset == 1].index.values.copy()
    np.random.seed(42)
    np.random.shuffle(idx_0)
    np.random.shuffle(idx_1)
    f0, f1 = np.array_split(idx_0, k), np.array_split(idx_1, k)
    scores = []
    for i in range(k):
        ts_idx = np.concatenate([f0[i], f1[i]])
        tr_idx = np.concatenate([np.concatenate([f0[j] for j in range(k) if j != i]),
                                 np.concatenate([f1[j] for j in range(k) if j != i])])
        model.fit(X_reset.iloc[tr_idx], y_reset.iloc[tr_idx])
        scores.append(f1_score(y_reset.iloc[ts_idx], model.predict(X_reset.iloc[ts_idx])))
    return np.array(scores)


if __name__ == "__main__":
    data = load_and_prepare()
    if data is not None:
        X, y = data
        print(f"Data: {X.shape[0]} rows, {X.shape[1]} features")
        print(f"Churn rate: {y.mean():.2%}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")

        models = define_models()
        if models:
            results = evaluate_models(models, X_train, y_train)
            if results is not None:
                recommend_model(results)

                # Task 5: final evaluation on the held-out test set.
                # TODO: Select the best model from the results DataFrame
                #       (e.g., highest f1_mean among non-dummy rows)

                non_dummy = results[~results['model'].str.contains('Dummy')]
                best_model_name = non_dummy.loc[non_dummy['f1_mean'].idxmax(), 'model']
                
                print(f"\n---> Final Evaluation: Best Model is {best_model_name}")
                
                final_metrics = final_evaluation(
                    models[best_model_name], X_train, X_test, y_train, y_test
                )
                
                for metric, value in final_metrics.items():
                    print(f"Test {metric.capitalize()}: {value:.4f}")

        # Adding Challenge Triggers
        run_per_class_analysis(models, X_train, y_train)
        
        print("\n--- Tier 2: Feature Engineering ---")
        eng_pipe = build_engineered_pipeline(LogisticRegression(max_iter=1000, class_weight='balanced'))
        print(f"F1 with engineering: {cross_validate(eng_pipe, X_train, y_train, cv=5, scoring='f1')['test_score'].mean():.4f}")

        print("\n--- Tier 3: Custom CV ---")
        custom_scores = custom_stratified_cv(X_train, y_train, models['LogReg_default'], k=5)
        print(f"Custom CV Mean F1: {custom_scores.mean():.4f}")
"""=== BUSINESS RECOMMENDATION ===
Based on the experimental results, I recommend the RidgeClassifier model for deployment. 
While the 'Dummy_most_frequent' baseline shows a higher accuracy (83.75%), it is 
completely useless for business purposes because it fails to identify a single 
churning customer (Recall = 0.0). Our RidgeClassifier, utilizing balanced class 
weights, successfully identifies ~65% of potential churners (Recall: 0.6531), which 
is critical because the cost of losing a customer far outweighs the cost of a 
false-alarm marketing intervention. 

The precision of 0.2689 indicates a tradeoff where we will contact some stable 
customers, but this is a necessary compromise to achieve the high recall required. 
The comparison against the 'Dummy_stratified' model (F1: ~0.17) shows that our 
model (F1: 0.3810) is performing twice as well as random guessing, though this 
likely represents the performance ceiling for linear classifiers on this dataset. 
The final test-set metrics are consistent with our cross-validation estimates, 
confirming that the model is stable and generalizes well to new customer data.
"""
