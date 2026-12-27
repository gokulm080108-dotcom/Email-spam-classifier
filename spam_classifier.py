import pandas as pd


from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

data = pd.read_csv("spam.csv", encoding="latin-1")

X = data["message"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model=make_pipeline(TfidfVectorizer(), MultinomialNB())

model.fit(X_train, y_train)

email=input("Enter your email message: ")
prediction = model.predict([email])

if prediction[0] == 'spam':
    print("This email is classified as SPAM.")
else:
    print("This email is classified as HAM.")