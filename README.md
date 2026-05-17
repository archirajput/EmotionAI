# EmotionAI 🎭

### Text-Based Emotion Analysis using NLP & Machine Learning

-----

## 📌 Overview

EmotionAI is a Natural Language Processing (NLP) system that detects human emotions from raw text. Given any piece of text, it classifies the emotion into one of 6 categories and provides confidence scores for each.

**Detected Emotions:**

|Emotion |Emoji|
|--------|-----|
|Happy   |😊    |
|Sad     |😢    |
|Angry   |😠    |
|Fear    |😨    |
|Surprise|😲    |
|Disgust |🤢    |

-----

## 🧠 How It Works

```
Raw Text
   ↓
Preprocessing (lowercase, remove special chars, tokenize)
   ↓
Stop Word Removal + Lemmatization
   ↓
TF-IDF Feature Extraction
   ↓
ML Model (Naive Bayes / SVM / Random Forest)
   ↓
Predicted Emotion + Confidence Scores
```

-----

## 🛠️ Tech Stack

- **Language:** Python 3.x
- **NLP:** NLTK (tokenization, lemmatization, stopwords)
- **ML Models:** Naive Bayes, SVM, Random Forest (scikit-learn)
- **Feature Extraction:** TF-IDF Vectorizer

-----

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/archirajput/EmotionAI.git
cd EmotionAI
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the program

```bash
python emotion_analysis.py
```

-----

## 💻 Sample Output

```
  Input   : I am so excited about my results!
  Emotion : HAPPY 😊
─────────────────────────────────────────────
  Confidence Scores:
    happy      ████████████████     82.4%
    surprise   ████                 12.1%
    sad                              3.2%
    angry                            1.5%
    fear                             0.5%
    disgust                          0.3%
```

-----

## 📂 Project Structure

```
EmotionAI/
│
├── emotion_analysis.py   # Main code — preprocessing, training, prediction
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

-----

## 📊 Text Preprocessing Steps

1. **Lowercasing** — Convert all text to lowercase for consistency
1. **Special Character Removal** — Remove punctuation, digits, symbols
1. **Tokenization** — Split text into individual words/tokens
1. **Stop Word Removal** — Eliminate common words (is, the, a…)
1. **Lemmatization** — Reduce words to their root form (running → run)
1. **TF-IDF Vectorization** — Convert cleaned text into numerical features

-----

## 🔮 Future Scope

- ⚡ **Real-Time Detection** — Live emotion analysis from social media feeds
- 🌐 **Multilingual Support** — Extend to Hindi, Spanish, French, etc.
- 💬 **Chatbot Integration** — Emotionally-aware chatbot responses
- 🤖 **Deep Learning** — LSTM / Transformer-based models for higher accuracy

-----

## 📚 Applications

- Social Media Sentiment Monitoring
- Customer Feedback Analysis
- Mental Health Support Tools
- Market Research & Brand Tracking
- Emotionally Intelligent Chatbots

-----

## 📄 License

This project is open source and available under the [MIT License](LICENSE).