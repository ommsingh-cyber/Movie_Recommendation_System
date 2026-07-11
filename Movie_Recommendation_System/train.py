import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neighbors import NearestNeighbors
import joblib

# Load dataset
movies = pd.read_csv("movies.csv")

# Convert movie titles into vectors
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(movies["title"])

# Train recommendation model
model = NearestNeighbors(n_neighbors=3, metric="cosine")
model.fit(X)

# Save model and vectorizer
joblib.dump(model, "movie_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Movie Recommendation Model Trained Successfully!")