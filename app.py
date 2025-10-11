from flask import Flask, render_template, request
from recommender import get_recommendations

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    movie = request.form['movie']
    recommendations = get_recommendations(movie)
    return render_template('results.html', movie=movie, recommendations=recommendations)

if __name__ == '__main__':
    app.run(debug=True)
