import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def main():
    # Load Iris dataset
    print("Loading Iris dataset...")
    iris = load_iris()
    X = iris.data
    y = iris.target
    target_names = iris.target_names

    # Split data into 80% train and 20% test
    print("Splitting data into 80% training and 20% testing...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=200),
        "Decision Tree Classifier": DecisionTreeClassifier(random_state=42),
        "Random Forest Classifier": RandomForestClassifier(random_state=42)
    }

    # Train and evaluate models
    results = []
    for name, model in models.items():
        print(f"\n{'='*40}")
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        
        print(f"Evaluating {name}...")
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        report_dict = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
        
        print(f"Accuracy: {accuracy:.4f}")
        print("Classification Report:")
        print(classification_report(y_test, y_pred, target_names=target_names))
        
        # Store results
        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision (weighted)": report_dict['weighted avg']['precision'],
            "Recall (weighted)": report_dict['weighted avg']['recall'],
            "F1-Score (weighted)": report_dict['weighted avg']['f1-score']
        })

    # Save results to CSV
    results_df = pd.DataFrame(results)
    output_file = "iris_classification_results.csv"
    results_df.to_csv(output_file, index=False)
    print(f"\nResults saved to {output_file}")

if __name__ == "__main__":
    main()
