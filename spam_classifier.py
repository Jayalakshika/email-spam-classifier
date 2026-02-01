# Email Spam Classifier - Simple NLP (No sklearn, No scipy)

import pandas as pd
import nltk
import string
import math
from nltk.corpus import stopwords

# Download stopwords (first run only)
nltk.download('stopwords')

# Load dataset
data = pd.read_csv("data/spam.csv")

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in stopwords.words("english")]
    return words

# Separate spam and ham words
spam_words = []
ham_words = []

for index, row in data.iterrows():
    words = clean_text(row["text"])
    if row["label"] == "spam":
        spam_words.extend(words)
    else:
        ham_words.extend(words)

# Count word frequencies
spam_word_count = {}
ham_word_count = {}

for word in spam_words:
    spam_word_count[word] = spam_word_count.get(word, 0) + 1

for word in ham_words:
    ham_word_count[word] = ham_word_count.get(word, 0) + 1

total_spam = len(spam_words)
total_ham = len(ham_words)

# =========================
# PREDICTION FUNCTION
# =========================
def predict_email(email):
    words = clean_text(email)
    spam_score = 0
    ham_score = 0

    for word in words:
        # Laplace smoothing
        spam_prob = (spam_word_count.get(word, 0) + 1) / (total_spam + len(spam_word_count))
        ham_prob = (ham_word_count.get(word, 0) + 1) / (total_ham + len(ham_word_count))

        spam_score += math.log(spam_prob)
        ham_score += math.log(ham_prob)

    if spam_score > ham_score:
        return "SPAM ❌"
    else:
        return "HAM ✅"

# =========================
# TESTING
# =========================
print("Test 1:", predict_email("Win free money now"))
print("Test 2:", predict_email("Hi are you coming today"))
print("Test 3:", predict_email("Limited offer claim your prize"))
print("Test 4:", predict_email("Please call me tomorrow"))
