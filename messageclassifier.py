# spam_classifier.py
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

messages = ["Win a car now!", "Hi, how are you?", "Claim your free prize", "Let’s catch up later"]
labels = [1, 0, 1, 0]  # 1 = spam

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(messages)
model = MultinomialNB()
model.fit(X, labels)

msg = input("Enter message: ")
pred = model.predict(vectorizer.transform([msg]))
print("Spam" if pred[0] else "Not Spam")
