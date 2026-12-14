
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
from tensorflow.keras.layers import Embedding, LSTM, GRU, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras import backend as K
from sklearn.utils.class_weight import compute_class_weight

# Load and clean data
df = pd.read_csv('track-a.csv')  # Ensure the path is correct
df['text'] = df['text'].astype(str)

# Clean the data
df['cleaned_text'] = df['text'].apply(lambda x: re.sub(r'@[A-Za-z0-9_]+|http\S+|#', '', x.lower()))

# Remove duplicates
df.drop_duplicates(subset=['cleaned_text'], inplace=True)

# Download stopwords if needed
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Remove stopwords
df['cleaned_text'] = df['cleaned_text'].apply(lambda x: ' '.join([w for w in x.split() if w not in stop_words]))

# Define features and labels
X = df['cleaned_text']
cols_to_drop = ['text', 'cleaned_text']
if 'id' in df.columns:
    cols_to_drop.append('id')
unnamed_cols = [col for col in df.columns if 'Unnamed' in col]
cols_to_drop.extend(unnamed_cols)

# Extract labels and only keep numerical columns
y = df.drop(columns=cols_to_drop, errors='ignore')
y = y.select_dtypes(include=np.number)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Tokenization with vocab size and OOV token
tokenizer = Tokenizer(num_words=10000, oov_token='<OOO>')
tokenizer.fit_on_texts(X_train)
X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

# Padding
max_len = max([len(seq) for seq in X_train_seq])
X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=max_len, padding='post')

# Train-validation split
X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train_pad, y_train.values, test_size=0.2, random_state=42)

# Compute class weights to handle imbalance
class_weights = compute_class_weight('balanced', classes=np.unique(y_train.values), y=y_train.values.flatten())
class_weight_dict = {i: class_weights[i] for i in range(len(class_weights))}

# Model Architecture (with GRU + Bidirectional Layer)
model = Sequential()
model.add(Embedding(input_dim=10000, output_dim=128))
model.add(Bidirectional(GRU(128, return_sequences=True)))  # GRU instead of LSTM with Bidirectional
model.add(Dropout(0.5))
model.add(GRU(64))  # Second GRU layer
model.add(Dropout(0.3))
model.add(Dense(y_train_split.shape[1], activation='sigmoid'))

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy', metrics=['accuracy'])

# Early stopping
es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train the model
history = model.fit(X_train_split, y_train_split, epochs=40, batch_size=64,
                    validation_data=(X_val_split, y_val_split), callbacks=[es], class_weight=class_weight_dict)

# Evaluate the model on the test set
loss, accuracy = model.evaluate(X_test_pad, y_test.values)

# Print the evaluation
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Make predictions on the test set
y_pred = model.predict(X_test_pad)

# Convert predictions to binary labels
y_pred_binary = (y_pred > 0.5).astype(int)

# Calculate F1 score for each label (weighted average)
f1_weighted = f1_score(y_test.values, y_pred_binary, average='weighted')
print(f"Weighted F1 Score: {f1_weighted:.4f}")

# Implement TF-IDF Vectorization
tfidf_vectorizer = TfidfVectorizer(max_features=10000)
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

# Define TF-IDF Model
model_tfidf = Sequential()
model_tfidf.add(Dense(128, input_shape=(X_train_tfidf.shape[1],), activation='relu'))
model_tfidf.add(Dropout(0.5))
model_tfidf.add(Dense(100, activation='relu'))
model_tfidf.add(Dropout(0.3))
model_tfidf.add(Dense(y_train.shape[1], activation='sigmoid'))

# Compile the model with weighted binary crossentropy
model_tfidf.compile(optimizer=RMSprop(learning_rate=0.001),
                    loss='binary_crossentropy', metrics=['accuracy'])

# Train the TF-IDF model
history_tfidf = model_tfidf.fit(X_train_tfidf, y_train_split.values, epochs=40, batch_size=64,
                                validation_data=(X_test_tfidf, y_test.values), callbacks=[es])

# Evaluate the TF-IDF model
loss_tfidf, accuracy_tfidf = model_tfidf.evaluate(X_test_tfidf, y_test.values)
print(f"TF-IDF Test Loss: {loss_tfidf:.4f}")
print(f"TF-IDF Test Accuracy: {accuracy_tfidf:.4f}")

# Final Predictions using TF-IDF Model
y_pred_tfidf = model_tfidf.predict(X_test_tfidf)
y_pred_binary_tfidf = (y_pred_tfidf > 0.5).astype(int)

# Weighted F1 Score for TF-IDF
f1_weighted_tfidf = f1_score(y_test.values, y_pred_binary_tfidf, average='weighted')
print(f"Weighted F1 Score (TF-IDF): {f1_weighted_tfidf:.4f}")
