import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import requests

def load_banknote_data():
    """
    Load the banknote authentication dataset from UCI ML Repository
    """
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt"
    
    # Column names based on the dataset description
    column_names = ['variance', 'skewness', 'curtosis', 'entropy', 'class']
    
    try:
        # Read the data
        data = pd.read_csv(url, names=column_names)
        return data
    except Exception as e:
        print(f"Error loading data from URL: {e}")
        print("Creating sample data for testing...")
        
        # Create sample data based on typical banknote authentication ranges
        np.random.seed(42)
        n_samples = 1000
        
        # Generate sample data with realistic ranges for banknote features
        variance = np.random.normal(0, 1, n_samples)
        skewness = np.random.normal(0, 1, n_samples)
        curtosis = np.random.normal(0, 1, n_samples)
        entropy = np.random.normal(0, 1, n_samples)
        
        # Create binary target (0 for fake, 1 for real)
        # Using a simple rule to create some correlation
        target = ((variance > 0).astype(int) + (skewness > 0).astype(int) + 
                  (curtosis > 0).astype(int) + (entropy > 0).astype(int)) >= 2
        target = target.astype(int)
        
        data = pd.DataFrame({
            'variance': variance,
            'skewness': skewness,
            'curtosis': curtosis,
            'entropy': entropy,
            'class': target
        })
        
        return data

def train_decision_tree():
    """
    Train a decision tree classifier on the banknote authentication dataset
    """
    print("Loading banknote authentication dataset...")
    data = load_banknote_data()
    
    print(f"Dataset shape: {data.shape}")
    print(f"Dataset columns: {data.columns.tolist()}")
    print(f"Class distribution:\n{data['class'].value_counts()}")
    
    # Separate features and target
    X = data[['variance', 'skewness', 'curtosis', 'entropy']]
    y = data['class']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Create and train the decision tree classifier
    dt_classifier = DecisionTreeClassifier(
        random_state=42,
        max_depth=10,  # Limit depth to prevent overfitting
        min_samples_split=5,
        min_samples_leaf=2
    )
    
    print("Training the decision tree model...")
    dt_classifier.fit(X_train, y_train)
    
    # Make predictions
    y_pred = dt_classifier.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the model
    joblib.dump(dt_classifier, 'banknote_model.joblib')
    print("\nModel saved as 'banknote_model.joblib'")
    
    # Print feature importances
    feature_names = ['variance', 'skewness', 'curtosis', 'entropy']
    importances = dt_classifier.feature_importances_
    
    print("\nFeature Importances:")
    for name, importance in zip(feature_names, importances):
        print(f"{name}: {importance:.4f}")
    
    return dt_classifier

if __name__ == "__main__":
    model = train_decision_tree()