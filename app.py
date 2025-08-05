import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()

tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

st.title("EMAIL/SMS SPAM CLASSIFIER")


# 1- Text preprocessing
def text_transformation(text):
    text = text.lower()  # Converting every letter in lowercase
    text = nltk.word_tokenize(text)  # Bresking text into words
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)  # WILL REMOVE ALL THE SPECIAL CHARACTERS LIKE !@#$%^&
    text = y[:]
    y.clear()
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)  ## REMOVING ALL PUNCTUATIONS AND UNNECESSARY WORDS
    text = y[:]
    y.clear()
    for i in text:
        y.append(ps.stem(i))  # stemming

    return " ".join(y)

inpt_msg = st.text_input("Please Enter The Email")
if st.button('Classify'):


    transformed_text = text_transformation(inpt_msg)

    # 2 - Vectorize
    input_vec = tfidf.transform([transformed_text])

    #3- Predict
    result = model.predict(input_vec)[0]

    #4 - Display Result
    if result == 1:
        st.header("Spam Message !")
    else:
        st.header("Not a Spam Message ")