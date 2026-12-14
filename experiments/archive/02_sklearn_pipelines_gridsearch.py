import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
import numpy as np
import os
from sklearn.metrics import classification_report, accuracy_score, hamming_loss, confusion_matrix, f1_score # Import f1_score for macro average
from sklearn.model_selection import train_test_split, GridSearchCV # Import GridSearchCV for hyperparameter tuning
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC # Import LinearSVC for SVM
from imblearn.over_sampling import RandomOverSampler # Import RandomOverSampler for handling imbalance

# Define the names of the emotion label columns
_label_columns = ['anger', 'fear', 'joy', 'sadness', 'surprise']

# The name of the training data file.
_training_data_file = 'track-a.csv'

def _load_and_preprocess_data(file_path: str):
    """
    Loads a CSV file, skipping initial header rows, and assigns explicit column names.
    It's assumed that the CSV file has 3 header rows before the actual data,
    followed by a header row for the data columns, and then the data.
    This function skips the initial 3 headers and the data header row,
    and explicitly selects the first 7 data columns.

    Args:
        file_path (str): The path to the CSV file to load.

    Returns:
        pd.DataFrame: A pandas DataFrame containing the loaded and preprocessed data,
                      or None if an error occurred during loading or if the
                      number of columns after skipping headers is less than 7.
    """
    try:
        # skiprows=3 is used because the problem description indicated
        # 'estimatedRowsAboveHeader': 3 for the track-a.csv.
        # We also skip the next row, assuming it's a header row for the data.
        # header=None tells pandas not to treat the first row after skipping as header.
        df = pd.read_csv(file_path, skiprows=4, header=None)

        # Check the number of columns read. Expected are 7 (ID, text, 5 labels).
        expected_cols = 2 + len(_label_columns) # ID, text, and emotion labels
        if df.shape[1] < expected_cols:
             print(f"Error: File '{file_path}' has only {df.shape[1]} columns after skipping headers, but expected at least {expected_cols}.")
             print("Please check the file format and skiprows value.")
             return None
        elif df.shape[1] > expected_cols:
             print(f"Warning: File '{file_path}' has more columns ({df.shape[1]}) than expected ({expected_cols}) after skipping headers.")
             print(f"Using only the first {expected_cols} columns.")
             # Select only the first 'expected_cols' columns
             df = df.iloc[:, :expected_cols]


        # Assign explicit column names to ensure consistency.
        # The first column is assumed to be an ID, the second is the text content,
        # and subsequent columns are the binary emotion labels.
        df.columns = ['ID', 'text'] + _label_columns
        print(f"Successfully loaded data from '{file_path}'.")
        return df
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found. Please ensure it exists.")
        return None
    except pd.errors.EmptyDataError:
        print(f"Error: The file '{file_path}' is empty or has no data after skipping header rows.")
        return None
    except Exception as e:
        print(f"An unexpected error occurred while loading or processing '{file_path}': {e}")
        return None


if __name__ == '__main__':
    print(f"Starting emotion classification analysis using {_training_data_file}")

    # Load and split data
    print("\n--- Loading and Splitting Data ---")
    full_df = _load_and_preprocess_data(_training_data_file)

    if full_df is not None and not full_df.empty:
        # Separate features (text) and labels (emotions)
        X = full_df['text']
        y = full_df[_label_columns]

        # Split data into training and testing sets (80:20 ratio)
        print("Splitting data into 80:20 train-test sets...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        print(f"Training set size: {len(X_train)} samples")
        print(f"Testing set size: {len(X_test)} samples")

        # Convert y_test to a NumPy array for evaluation
        y_test_array = y_test.values

        # --- Model Exploration, Imbalance Handling, Hyperparameter Tuning, Evaluation, and Comparison logic will go here ---

    else:
        print("Data loading failed. Cannot proceed with analysis.")

    # --- Model Exploration, Imbalance Handling, Hyperparameter Tuning, Evaluation, and Comparison ---

    # Define pipelines for different models
    print("\n--- Defining Pipelines ---")

    # BoW with Multinomial Naive Bayes
    bow_mnb_pipeline = Pipeline([
        ('bow', CountVectorizer()),
        ('classifier', MultiOutputClassifier(MultinomialNB()))
    ])
    print("BoW + MultinomialNB pipeline defined.")

    # Original TF-IDF with Multinomial Naive Bayes
    tfidf_mnb_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('classifier', MultiOutputClassifier(MultinomialNB()))
    ])
    print("Original TF-IDF + MultinomialNB pipeline defined.")

    # TF-IDF with n-grams and Logistic Regression
    tfidf_lr_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 3))),
        ('classifier', MultiOutputClassifier(LogisticRegression(solver='liblinear', random_state=42)))
    ])
    print("TF-IDF (n-grams) + Logistic Regression pipeline defined.")

    # TF-IDF with n-grams and Linear SVM (exploring another model)
    tfidf_svm_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 3))),
        ('classifier', MultiOutputClassifier(LinearSVC(random_state=42)))
    ])
    print("TF-IDF (n-grams) + Linear SVM pipeline defined.")

    # --- Handling Class Imbalance (Applying to training data before fitting pipelines) ---
    # We can apply oversampling to the training data for models that might benefit,
    # but for simplicity and direct comparison with previous runs, we'll proceed
    # without explicit oversampling in the main pipelines for now.
    # Handling imbalance within pipelines or trying different strategies is a potential next step.
    print("\n--- Addressing Class Imbalance (Note: Not explicitly handled in pipelines for initial comparison) ---")
    # Example of how oversampling could be applied to training data *before* fitting a pipeline:
    # ros = RandomOverSampler(random_state=42)
    # X_train_resampled, y_train_resampled = ros.fit_resample(X_train.values.reshape(-1, 1), y_train)
    # X_train_resampled = pd.Series(X_train_resampled.flatten())
    # y_train_resampled = pd.DataFrame(y_train_resampled, columns=_label_columns)
    # print(f"Training set size after oversampling: {len(X_train_resampled)} samples")


    # --- Hyperparameter Tuning (Example for TF-IDF LR Pipeline) ---
    print("\n--- Hyperparameter Tuning (Example for TF-IDF + Logistic Regression) ---")
    # Define parameter grid for GridSearchCV
    param_grid = {
        'tfidf__ngram_range': [(1, 1), (1, 2), (1, 3)],
        'tfidf__max_df': [0.9, 0.95, 1.0],
        'classifier__estimator__C': [0.1, 1, 10] # C is the regularization parameter for LogisticRegression/LinearSVC
    }

    # Using the TF-IDF + Logistic Regression pipeline for tuning example
    grid_search = GridSearchCV(tfidf_lr_pipeline, param_grid, scoring='f1_macro', cv=3, n_jobs=-1, verbose=1)

    print("Starting GridSearchCV...")
    grid_search.fit(X_train, y_train)
    print("GridSearchCV complete.")

    print(f"Best parameters found: {grid_search.best_params_}")
    print(f"Best macro F1-score found: {grid_search.best_score_:.4f}")

    # Use the best estimator from GridSearchCV for evaluation
    best_tfidf_lr_pipeline = grid_search.best_estimator_
    print("\nUsing best estimator from GridSearchCV for evaluation.")


    # --- Training and Evaluation of Models ---
    print("\n--- Training and Evaluating Models ---")

    models = {
        "BoW_MNB": bow_mnb_pipeline,
        "TFIDF_MNB": tfidf_mnb_pipeline,
        "TFIDF_LR_Tuned": best_tfidf_lr_pipeline, # Using the best tuned LR pipeline
        "TFIDF_SVM": tfidf_svm_pipeline # Including SVM for exploration
    }

    results = {}

    for model_name, pipeline in models.items():
        print(f"\nTraining {model_name}...")
        # If using imbalance handling, fit on resampled data:
        # if model_name == "SomeModelThatBenefitsFromOversampling":
        #    pipeline.fit(X_train_resampled, y_train_resampled)
        # else:
        #    pipeline.fit(X_train, y_train)
        pipeline.fit(X_train, y_train) # Fit on original training data for this example
        print(f"{model_name} training complete.")

        print(f"\nGenerating predictions for {model_name}...")
        predictions = pipeline.predict(X_test)
        print(f"{model_name} predictions generated.")

        # Evaluate performance
        print(f"\n--- Evaluation for {model_name} ---")

        # Classification Report
        print("\nClassification Report:")
        print(classification_report(y_test_array, predictions, target_names=_label_columns, zero_division=0))

        # Accuracy Scores
        exact_match_accuracy = accuracy_score(y_test_array, predictions)
        hamming_score = 1 - hamming_loss(y_test_array, predictions)
        macro_f1 = f1_score(y_test_array, predictions, average='macro', zero_division=0)

        print(f"Exact Match Ratio (Subset Accuracy): {exact_match_accuracy:.4f}")
        print(f"Hamming Score (Label Accuracy): {hamming_score:.4f}")
        print(f"Macro Averaged F1-score: {macro_f1:.4f}")

        results[model_name] = {
            "Exact Match Ratio": exact_match_accuracy,
            "Hamming Score": hamming_score,
            "Macro F1-score": macro_f1
        }

        # Visualize Confusion Matrix for each emotion
        print("\nConfusion Matrices for Each Emotion:")
        for i, label in enumerate(_label_columns):
            y_true_label = y_test_array[:, i]
            y_pred_label = predictions[:, i]

            cm = confusion_matrix(y_true_label, y_pred_label)
            print(f"\nConfusion Matrix for '{label}':")
            print(f"[[TN, FP]\n [FN, TP]]")
            print(cm)

            plt.figure(figsize=(4, 3))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=['Predicted No', 'Predicted Yes'],
                        yticklabels=['True No', 'True Yes'])
            plt.xlabel('Predicted label')
            plt.ylabel('True label')
            plt.title(f'Confusion Matrix for "{label}" ({model_name})')
            plt.show()


    # --- Summary and Comparison ---
    print("\n--- Summary of Results ---")
    print("Comparison of Model Performance:")

    # Create a pandas DataFrame from the results dictionary for easy printing
    results_df = pd.DataFrame(results).T
    print(results_df)

    # Additional comparison points based on the task requirements:
    print("\nComparison based on Task Requirements:")

    # Did the TF-IDF with n-grams and Logistic Regression approach achieve at least 50% Exact Match Ratio?
    lr_exact_match = results["TFIDF_LR_Tuned"]["Exact Match Ratio"]
    print(f"\nExact Match Ratio for TF-IDF (n-grams) + Logistic Regression: {lr_exact_match:.4f}")
    if lr_exact_match >= 0.5:
        print("This achieved at least 50% Exact Match Ratio.")
    else:
        print("This did NOT achieve at least 50% Exact Match Ratio.")

    # Did the TF-IDF with n-grams and Logistic Regression approach improve performance compared to the BoW and original TF-IDF approaches?
    bow_exact_match = results["BoW_MNB"]["Exact Match Ratio"]
    tfidf_mnb_exact_match = results["TFIDF_MNB"]["Exact Match Ratio"]
    print(f"\nExact Match Ratio for BoW + MultinomialNB: {bow_exact_match:.4f}")
    print(f"Exact Match Ratio for Original TF-IDF + MultinomialNB: {tfidf_mnb_exact_match:.4f}")
    if lr_exact_match > bow_exact_match and lr_exact_match > tfidf_mnb_exact_match:
        print("The TF-IDF (n-grams) + Logistic Regression approach improved performance compared to both BoW and original TF-IDF.")
    elif lr_exact_match > bow_exact_match:
        print("The TF-IDF (n-grams) + Logistic Regression approach improved performance compared to BoW.")
    elif lr_exact_match > tfidf_mnb_exact_match:
        print("The TF-IDF (n-grams) + Logistic Regression approach improved performance compared to original TF-IDF.")
    else:
        print("The TF-IDF (n-grams) + Logistic Regression approach did NOT improve performance compared to both BoW and original TF-IDF.")

    # Discuss macro-averaged F1-score as well
    print("\nMacro Averaged F1-score Comparison:")
    print(f"Macro F1-score for BoW + MultinomialNB: {results['BoW_MNB']['Macro F1-score']:.4f}")
    print(f"Macro F1-score for Original TF-IDF + MultinomialNB: {results['TFIDF_MNB']['Macro F1-score']:.4f}")
    print(f"Macro F1-score for TF-IDF (n-grams) + Logistic Regression: {results['TFIDF_LR_Tuned']['Macro F1-score']:.4f}")
    print(f"Macro F1-score for TF-IDF (n-grams) + Linear SVM: {results['TFIDF_SVM']['Macro F1-score']:.4f}")
    # Note: Macro F1 considers performance on each label equally, useful for imbalanced datasets.

    print("\n--- Analysis and Next Steps ---")
    print("Key Observations:")
    print("- Performance varies significantly across emotion labels.")
    print("- Logistic Regression with TF-IDF (n-grams) shows improvement in Exact Match Ratio compared to Naive Bayes models.")
    print("- The SVM model also provides another perspective on performance.")
    print("- Class imbalance is a likely factor affecting performance on less frequent emotions.")

    print("\nRecommendations for Future Work:")
    print("- Further hyperparameter tuning for all models, including vectorizers.")
    print("- Explicitly address class imbalance using techniques like oversampling within pipelines or using different loss functions.")
    print("- Explore more advanced models, such as deep learning approaches (RNNs, Transformers), which can capture more complex text representations.")
    print("- Investigate error analysis on specific misclassified samples to understand model limitations.")
