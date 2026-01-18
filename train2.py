from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# Sample dataset
commands = ["open Google", "play music", "set a timer", "what is the weather", "exit"]
actions = ["open_browser", "play_music", "set_timer", "get_weather", "exit_program"]

# Convert text to feature vectors
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(commands)

# Train a classifier
clf = RandomForestClassifier()
clf.fit(X, actions)

# Predict the action for a new command
new_command = "open Google"
X_new = vectorizer.transform([new_command])
predicted_action = clf.predict(X_new)[0]
print(f"Predicted action: {predicted_action}")
