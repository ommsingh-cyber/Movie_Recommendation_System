import pandas as pd
import joblib

# Load model and vectorizer
model = joblib.load("movie_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
movies = pd.read_csv("movies.csv")

print("===== Movie Recommendation System =====")

while True:
    movie = input("Enter a movie name: ")

    movie_vector = vectorizer.transform([movie])

    distances, indices = model.kneighbors(movie_vector)

    print("\nRecommended Movies:")
    for i in indices[0]:
        print("-", movies.iloc[i]["title"])

    again = input("\nSearch another movie? (yes/no): ").lower()
    if again != "yes":
        print("Thank you for using Movie Recommendation System!")
        break