# SMS / Email Spam Classifier

A Python machine-learning project that classifies a text message as **spam** or **ham** (not spam). The project combines natural language processing, TF-IDF feature extraction, and a Multinomial Naive Bayes classifier with a simple Streamlit interface.

The notebook covers the complete workflow from data cleaning and exploratory analysis to model comparison and saving the trained artifacts. The app loads those artifacts to make predictions without retraining the model.

## Features

- Interactive Streamlit interface for classifying user-entered messages.
- Text preprocessing with NLTK: tokenization, stop-word removal, and Porter stemming.
- TF-IDF vectorization with up to 3,000 features.
- A trained Multinomial Naive Bayes model saved as a reusable artifact.
- Exploratory data analysis, word clouds, and comparison of three Naive Bayes variants.

## How it works

```text
Input message
     |
     v
Lowercase + tokenize
     |
     v
Remove non-alphanumeric tokens and English stop words
     |
     v
Porter stemming
     |
     v
TF-IDF vectorizer
     |
     v
Multinomial Naive Bayes
     |
     v
Spam (1) or Ham (0)
```

The same text preprocessing is used during training in the notebook and during inference in `app.py`. The Streamlit app loads `vectorizer.pkl` and `model.pkl`, transforms the input, and displays either **Spam Message !** or **Not a Spam Message**.

## Dataset and training

The repository includes `spam.csv`, a labeled SMS dataset. The notebook:

1. Loads the CSV using Latin-1 encoding and removes unused columns.
2. Encodes ham as `0` and spam as `1`, checks for missing values, and removes duplicate messages.
3. Analyzes message lengths, word counts, class distribution, and common words.
4. Compares CountVectorizer and TF-IDF representations with Gaussian, Multinomial, and Bernoulli Naive Bayes.
5. Selects TF-IDF with Multinomial Naive Bayes and exports the fitted artifacts.

| Dataset statistic | Count |
| --- | ---: |
| Original messages | 5,572 |
| Duplicates removed | 403 |
| Messages after cleaning | 5,169 |
| Ham | 4,516 |
| Spam | 653 |

## Model performance

The following results are recorded in the training notebook for the TF-IDF experiments (80/20 split, random state 2):

| Model | Accuracy | Spam precision |
| --- | ---: | ---: |
| Gaussian Naive Bayes | 87.43% | 51.82% |
| **Multinomial Naive Bayes (selected)** | **97.10%** | **100.00%** |
| Bernoulli Naive Bayes | 98.36% | 99.19% |

Multinomial Naive Bayes was selected because it produced no false positives on that notebook's test split. It identified 108 of the 138 spam messages (78.26% recall) and correctly classified all 896 ham messages.

These are saved exploratory results, not a guarantee of accuracy on new messages. The notebook fits the vectorizer before the train/test split; a stronger evaluation would fit it on training data only and use a stratified or independent test set.

## Tech stack

| Component | Tools |
| --- | --- |
| Language | Python |
| Web interface | Streamlit |
| NLP | NLTK |
| Machine learning | scikit-learn |
| Analysis and visualization | Pandas, NumPy, Matplotlib, Seaborn, WordCloud |
| Training environment | Jupyter Notebook |
| Model serialization | Pickle |

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/raghav-agarwal-23/SMS-Classifier.git
cd SMS-Classifier
```

### 2. Create a virtual environment

The notebook was saved with Python 3.13.5. The serialized model and vectorizer record scikit-learn 1.6.1.

```bash
python -m venv .venv
```

Activate it:

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 3. Install app dependencies and NLTK data

```bash
python -m pip install streamlit nltk scikit-learn==1.6.1
python -m nltk.downloader punkt_tab stopwords
```

The repository does not currently include a requirements file. The scikit-learn version above matches the saved artifacts; if an artifact fails to load, check Python and its NumPy/SciPy dependencies for compatibility before retraining.

### 4. Run the application

```bash
streamlit run app.py
```

Open the local URL printed in the terminal, enter a message, and click **Classify**. The app uses the included model and vectorizer, so no training is required to run it.

Try entering a normal message (for example, `I'll call you when I get home.`) and a promotional message (for example, `Congratulations! Claim your free prize now.`) to see the classifier's predictions.

## Project structure

```text
SMS-Classifier/
├── app.py                  # Streamlit prediction interface
├── sms-classifier.ipynb    # Data analysis, training, and evaluation
├── spam.csv                # Labeled SMS dataset
├── model.pkl               # Trained Multinomial Naive Bayes model
├── vectorizer.pkl          # Fitted TF-IDF vectorizer
└── README.md
```

## Retraining the model

To explore the analysis or train the model again, install the additional notebook dependencies:

```bash
python -m pip install jupyter pandas numpy matplotlib seaborn wordcloud
jupyter notebook sms-classifier.ipynb
```

Run the notebook cells in order from the repository directory. The final export cell writes `model.pkl` and `vectorizer.pkl`. Keep these files together: they must use the same fitted vocabulary and model. Only load pickle artifacts from trusted sources.

## Limitations

- The training data consists of SMS messages; longer emails and other languages have not been separately evaluated.
- The model can miss spam, especially unfamiliar wording or patterns.
- The classifier is a learning project, not a replacement for a production email security filter.
