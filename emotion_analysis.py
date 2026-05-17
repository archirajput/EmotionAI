"""
EmotionAI - Text-Based Emotion Analysis
Minor Project II | CSE-AIML | Oriental College of Technology
Authors: Aishwarya Bhatnagar, Archi Rajput
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import pandas as pd

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ─────────────────────────────────────────────
# SAMPLE DATASET
# In real use: replace with a proper dataset like
# Kaggle's "Emotions" dataset or GoEmotions
# ─────────────────────────────────────────────

sample_data = [
    ("I am so happy today! Everything is going great.", "happy"),
    ("This is wonderful, I feel amazing!", "happy"),
    ("I love spending time with my friends.", "happy"),
    ("What a beautiful day, feeling joyful!", "happy"),
    ("I got promoted at work, super excited!", "happy"),

    ("I feel so sad and lonely right now.", "sad"),
    ("Everything went wrong today, I'm devastated.", "sad"),
    ("I miss my family so much, it hurts.", "sad"),
    ("Nothing is working out, I'm really down.", "sad"),
    ("I cried all night, feeling hopeless.", "sad"),

    ("I am absolutely furious about this situation!", "angry"),
    ("How dare they do this to me! I'm so angry.", "angry"),
    ("This is totally unfair, I'm outraged!", "angry"),
    ("I can't believe they betrayed my trust. I'm livid.", "angry"),
    ("Stop lying to me! I'm done with this nonsense!", "angry"),

    ("I'm terrified of what might happen next.", "fear"),
    ("There's something strange in the dark, I'm scared.", "fear"),
    ("I don't know what the future holds, it frightens me.", "fear"),
    ("The thought of failing makes me anxious and fearful.", "fear"),
    ("I feel a deep sense of dread and panic.", "fear"),

    ("I am shocked by this unexpected news!", "surprise"),
    ("Wow, I never expected this to happen!", "surprise"),
    ("This is completely unbelievable, I'm stunned.", "surprise"),
    ("I can't believe my eyes, this is amazing!", "surprise"),
    ("That came out of nowhere, totally surprised!", "surprise"),

    ("That behavior is absolutely disgusting.", "disgust"),
    ("I feel sick just thinking about it.", "disgust"),
    ("This is revolting, I can't stand it.", "disgust"),
    ("How can people be so vile and cruel?", "disgust"),
    ("The smell was horrible, I nearly threw up.", "disgust"),
]


# ─────────────────────────────────────────────
# STEP 1: TEXT PREPROCESSING
# ─────────────────────────────────────────────

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    def preprocess(self, text):
        # Lowercase
        text = text.lower()

        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Tokenize
        tokens = word_tokenize(text)

        # Remove stop words and lemmatize
        tokens = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words and token not in string.punctuation
        ]

        return ' '.join(tokens)


# ─────────────────────────────────────────────
# STEP 2: FEATURE EXTRACTION (TF-IDF)
# ─────────────────────────────────────────────

class EmotionClassifier:
    def __init__(self, model_type='naive_bayes'):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.model_type = model_type
        self.model = self._select_model()

    def _select_model(self):
        models = {
            'naive_bayes': MultinomialNB(),
            'svm': SVC(kernel='linear', probability=True),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
        }
        return models.get(self.model_type, MultinomialNB())

    def prepare_data(self, data):
        texts = [self.preprocessor.preprocess(text) for text, label in data]
        labels = [label for text, label in data]
        return texts, labels

    def train(self, data):
        texts, labels = self.prepare_data(data)
        X = self.vectorizer.fit_transform(texts)
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=0.2, random_state=42
        )
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)

        print(f"\n{'='*45}")
        print(f"  Model: {self.model_type.replace('_', ' ').title()}")
        print(f"{'='*45}")
        print(f"  Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
        if len(set(y_test)) > 1:
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred, zero_division=0))

    def predict(self, text):
        processed = self.preprocessor.preprocess(text)
        vectorized = self.vectorizer.transform([processed])
        prediction = self.model.predict(vectorized)[0]

        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(vectorized)[0]
            classes = self.model.classes_
            confidence = dict(zip(classes, [round(p * 100, 2) for p in proba]))
        else:
            confidence = {prediction: 100.0}

        return prediction, confidence


# ─────────────────────────────────────────────
# STEP 3: EMOTION EMOJI MAPPER
# ─────────────────────────────────────────────

EMOTION_EMOJI = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😠",
    "fear": "😨",
    "surprise": "😲",
    "disgust": "🤢",
}


# ─────────────────────────────────────────────
# STEP 4: MAIN INTERFACE
# ─────────────────────────────────────────────

def analyze_emotion(text, classifier):
    emotion, confidence = classifier.predict(text)
    emoji = EMOTION_EMOJI.get(emotion, "🤔")

    print(f"\n{'─'*45}")
    print(f"  Input   : {text}")
    print(f"  Emotion : {emotion.upper()} {emoji}")
    print(f"{'─'*45}")
    print("  Confidence Scores:")
    for emo, score in sorted(confidence.items(), key=lambda x: -x[1]):
        bar = '█' * int(score / 5)
        print(f"    {emo:<10} {bar:<20} {score:.1f}%")
    print(f"{'─'*45}")
    return emotion, confidence


def main():
    print("\n" + "="*45)
    print("       EmotionAI - Emotion Detector")
    print("  Text-Based NLP Emotion Analysis System")
    print("="*45)

    # Train model (default: Naive Bayes)
    print("\n[*] Training model on sample dataset...")
    classifier = EmotionClassifier(model_type='naive_bayes')
    classifier.train(sample_data)

    # Test examples
    test_sentences = [
        "I am so excited about my results!",
        "I feel deeply sad and empty inside.",
        "This is absolutely disgusting behavior.",
        "I am very angry at what happened.",
        "That jump scared me so much!",
        "Wow, I can't believe this happened!",
    ]

    print("\n[*] Testing on sample sentences:\n")
    for sentence in test_sentences:
        analyze_emotion(sentence, classifier)

    # Interactive mode
    print("\n" + "="*45)
    print("  Interactive Mode — Type your text below")
    print("  (Type 'quit' to exit)")
    print("="*45)

    while True:
        user_input = input("\n  Enter text: ").strip()
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\n  Thanks for using EmotionAI! Goodbye 👋\n")
            break
        if not user_input:
            print("  Please enter some text.")
            continue
        analyze_emotion(user_input, classifier)


if __name__ == "__main__":
    main()