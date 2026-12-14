import re
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.feature_extraction.text import TfidfVectorizer

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras import backend as K


# Load and clean data
# Changed from processed_data.parquet to track-a.csv
df = pd.read_csv('track-a.csv')
df['text'] = df['text'].astype(str)

# Handle potential missing 'cleaned_text' column if not in CSV
if 'cleaned_text' not in df.columns:
    df['cleaned_text'] = df['text'].apply(
        lambda x: re.sub(r'@[A-Za-z0-9_]+|http\S+|#', '', x.lower()))
else:
    # Clean existing 'cleaned_text' if it exists
    df['cleaned_text'] = df['cleaned_text'].apply(
        lambda x: re.sub(r'@[A-Za-z0-9_]+|http\S+|#', '', x.lower()))


# Drop duplicates
df.drop_duplicates(subset=['cleaned_text'], inplace=True)

# Download stopwords if needed
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Remove stopwords
df['cleaned_text'] = df['cleaned_text'].apply(
    lambda x: ' '.join([w for w in x.split() if w not in stop_words]))

# Define features and labels (assuming labels already binarized)
X = df['cleaned_text']
# Drop the 'text', 'cleaned_text', 'id' columns and any 'Unnamed' columns from the target variable y
# Adjusted column dropping for potential CSV format
cols_to_drop = ['text', 'cleaned_text']
if 'id' in df.columns:
    cols_to_drop.append('id')
unnamed_cols = [col for col in df.columns if 'Unnamed' in col]
cols_to_drop.extend(unnamed_cols)

# Use errors='ignore' to handle cases where columns don't exist
y = df.drop(columns=cols_to_drop, errors='ignore')

# Select only numerical columns for labels
y = y.select_dtypes(include=np.number)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Tokenization with vocab size and OOV token
tokenizer = Tokenizer(num_words=10000, oov_token='<OOO>')
tokenizer.fit_on_texts(X_train)
X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

# Padding
max_len = max([len(seq) for seq in X_train_seq])
X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=max_len, padding='post')

# Perform train-validation split on padded data
X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train_pad, y_train.values, test_size=0.2, random_state=42)


# Model
model = Sequential()
model.add(Embedding(input_dim=10000, output_dim=128))
model.add(LSTM(128, return_sequences=True))
model.add(Dropout(0.5))
model.add(LSTM(64))  # Removed the third LSTM layer
model.add(Dropout(0.3))
model.add(Dense(y_train_split.shape[1], activation='sigmoid'))

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy', metrics=['accuracy'])

# Early stopping
es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train
history = model.fit(X_train_split, y_train_split, epochs=40, batch_size=64,
                    validation_data=(X_val_split, y_val_split), callbacks=[es])

# Evaluate the model on the test set
loss, accuracy = model.evaluate(X_test_pad, y_test.values)

print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")


# Make predictions on the test set
y_pred = model.predict(X_test_pad)

# Convert predictions to binary labels (assuming a threshold of 0.5)
y_pred_binary = (y_pred > 0.5).astype(int)

# Calculate F1 score for each label and then average (micro, macro, or weighted)
# Using 'weighted' average as it accounts for label imbalance
f1_weighted = f1_score(y_test.values, y_pred_binary, average='weighted')

print(f"Weighted F1 Score: {f1_weighted:.4f}")


# Instantiate TfidfVectorizer
tfidf_vectorizer = TfidfVectorizer(max_features=10000)

# Fit and transform on the training data
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)

# Transform the testing data
X_test_tfidf = tfidf_vectorizer.transform(X_test)


def f1_score(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)  # Ensure y_true is float32
    # This variable is correct
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true, 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred, 0, 1)))

    # Corrected line: 'true_posives' changed to 'true_positives'
    precision = true_positives / (predicted_positives + K.epsilon())
    recall = true_positives / (possible_positives + K.epsilon())

    f1_val = 2 * (precision * recall) / (precision + recall + K.epsilon())
    return f1_val

# --- Custom Weighted Binary Crossentropy Loss ---


def weighted_binary_crossentropy_for_multilabel(y_true, y_pred, pos_weight_factor=1.0, neg_weight_factor=1.0):
    # Ensure y_true is float32
    y_true = tf.cast(y_true, tf.float32)

    epsilon = K.epsilon()
    y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)

    # Calculate loss for positive (y_true = 1) and negative (y_true = 0) examples
    # Apply pos_weight_factor where y_true is 1
    loss_pos = -y_true * K.log(y_pred) * pos_weight_factor

    # Apply neg_weight_factor where y_true is 0
    loss_neg = -(1 - y_true) * K.log(1 - y_pred) * neg_weight_factor

    return K.mean(loss_pos + loss_neg)

# --- Calculate pos_weight_factor based on your training data ---
# This assumes y_train is a NumPy array or pandas DataFrame/Series
# and has the shape (num_samples, num_labels) with 0s and 1s.
# We'll calculate the average ratio of negative to positive samples across all labels.


# Ensure y_train is a numpy array for calculations
y_train_np = y_train.values if hasattr(y_train, 'values') else y_train

# Calculate counts for each label
positive_counts_per_label = np.sum(y_train_np, axis=0)
total_samples = y_train_np.shape[0]
negative_counts_per_label = total_samples - positive_counts_per_label

# Avoid division by zero if a label has no positive samples
# Calculate weights per label and then average them
pos_weights_per_label = np.where(positive_counts_per_label > 0,
                                 negative_counts_per_label / positive_counts_per_label,
                                 1.0)  # Default to 1.0 if no positives

# You can use the mean of these weights, or be more sophisticated
pos_weight_factor_avg = np.mean(pos_weights_per_label)

print(f"Calculated positive weights per label: {pos_weights_per_label}")
print(
    f"Average positive weight factor for custom loss: {pos_weight_factor_avg:.2f}")


# --- Model Definition ---
model_tfidf = Sequential()

# Add the input layer with the correct input shape from the TF-IDF features
# Assuming X_train_tfidf is defined and has been processed
model_tfidf.add(Dense(128, input_shape=(
    X_train_tfidf.shape[1],), activation='relu'))
model_tfidf.add(Dropout(0.5))

# Add hidden layers (100 was the best)
model_tfidf.add(Dense(100, activation='relu'))
model_tfidf.add(Dropout(0.3))

# Add the output layer (5 labels/emotions)
model_tfidf.add(Dense(y_train.shape[1], activation='sigmoid'))

# --- Compile the new model with the custom weighted loss ---
# --- Compile the new model with the custom weighted loss ---
model_tfidf.compile(optimizer=RMSprop(learning_rate=0.001),
                    loss=lambda y_true, y_pred: weighted_binary_crossentropy_for_multilabel(
                        y_true, y_pred, pos_weight_factor=pos_weight_factor_avg),
                    metrics=['accuracy', f1_score])  # REMOVED 'loss' from here

model_tfidf.summary()


# --- Data Splitting (Crucial for proper validation and early stopping) ---
# Split your X_train_tfidf and y_train into training and validation sets
# It's good practice to stratify for multi-label if possible, or ensure random_state for reproducibility.
# For multi-label, a simple train_test_split might be okay, but more advanced methods exist if needed.
# Let's assume you have X_train_tfidf, y_train, X_test_tfidf, y_test already defined from your data loading.

# If you don't have a separate validation set from the start, create one from your training data:
X_train_split, X_val_tfidf, y_train_split, y_val_tfidf = train_test_split(
    # Stratify can be tricky for multi-label, set to None if issues
    X_train_tfidf, y_train, test_size=0.2, random_state=42, stratify=None
)

# Convert y_val_tfidf to numpy array for consistency if it's a pandas DataFrame
y_val_values = y_val_tfidf.values if hasattr(
    y_val_tfidf, 'values') else y_val_tfidf


# --- Early Stopping Configuration ---
# CHANGE: Monitor 'val_loss' and set mode to 'min'
es_tfidf = EarlyStopping(monitor='val_loss', patience=10,
                         mode='min', restore_best_weights=True)
# Increased patience slightly, as F1 can fluctuate.

# --- Train the Model ---
history_tfidf = model_tfidf.fit(
    X_train_split, y_train_split.values,  # Use the split training data
    epochs=60,
    batch_size=64,
    # Provide the validation data here
    validation_data=(X_val_tfidf, y_val_values),
    callbacks=[es_tfidf]
)

print("\nTraining complete. Model optimized with weighted binary crossentropy and early stopping on validation loss.")


# Evaluate the model on the test set
loss_tfidf, _, accuracy_tfidf = model_tfidf.evaluate(
    X_test_tfidf, y_test.values)

print(f"Test Loss (TF-IDF): {loss_tfidf:.4f}")
print(f"Test Accuracy (TF-IDF): {accuracy_tfidf:.4f}")

# Make predictions on the test set
y_pred_tfidf = model_tfidf.predict(X_test_tfidf)

# Convert predictions to binary labels (assuming a threshold of 0.5)
y_pred_binary_tfidf = (y_pred_tfidf > 0.5).astype(int)

# Calculate weighted F1 score
f1_weighted_tfidf = f1_score(
    y_test.values, y_pred_binary_tfidf, average='weighted')

print(f"Weighted F1 Score (TF-IDF): {f1_weighted_tfidf:.4f}")
