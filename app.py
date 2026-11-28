
import streamlit as st
import numpy as np
import re
import pandas as pd
import nltk

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Download stopwords
nltk.download('stopwords')

# Load data
news_df = pd.read_csv('train.csv.zip')
news_df = news_df.fillna(' ')

news_df['content'] = news_df['author'] + ' ' + news_df['title']

X = news_df['content'].values
y = news_df['label'].values

# Initialize stemming
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Stemming function
def stemming(content):
    stemmed_content = re.sub('[^a-zA-Z]', ' ', str(content))
    stemmed_content = stemmed_content.lower()
    stemmed_content = stemmed_content.split()

    stemmed_content = [
        ps.stem(word)
        for word in stemmed_content
        if word not in stop_words
    ]

    return ' '.join(stemmed_content)

# Process training data
news_df['content'] = news_df['content'].apply(stemming)

X = news_df['content'].values
y = news_df['label'].values

# Vectorization
vector = TfidfVectorizer()
X = vector.fit_transform(X)

# Split data
X_train, X_test, Y_train, Y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=2
)

# Train model
model = LogisticRegression()
model.fit(X_train, Y_train)

# Calculate accuracy
X_test_prediction = model.predict(X_test)
accuracy = accuracy_score(Y_test, X_test_prediction)

# Streamlit website
st.title('Fake News Detector')

st.write('Enter a news article to check whether it is Fake or Real.')

st.write(f'Model Accuracy: {accuracy * 100:.2f}%')

input_text = st.text_area('Enter News Article')

if st.button('Predict News'):

    if input_text.strip():

        processed_text = stemming(input_text)

        input_data = vector.transform([processed_text])

        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.error('The News is Fake')
        else:
            st.success('The News is Real')

    else:
        st.warning('Please enter a news article.')
