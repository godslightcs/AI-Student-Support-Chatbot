import json
import random
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


# Load training data from CSV
data = pd.read_csv("training_data.csv")

X = data["text"]
y = data["category"]

# Convert text into numbers for the model
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train the classifier
model = MultinomialNB()
model.fit(X_vectorized, y)


# Load chatbot responses from JSON
with open("responses.json", "r", encoding="utf-8") as file:
    responses_data = json.load(file)


# Words/phrases that should trigger urgent support immediately
urgent_keywords = [
    "disappear",
    "don't want to be here",
    "do not want to be here",
    "unsafe",
    "immediate help",
    "can't do this anymore",
    "cannot do this anymore",
    "help me now",
    "end it",
    "give up",
    "kill",
    "want to die",
    "suicidal",
    "suicide",
    "off myself"]


# Short replies that usually continue the previous topic
follow_up_phrases = [
    "it is my fault",
    "it's my fault",
    "what should i do",
    "they won't stop",
    "no one believes me",
    "i don't know",
    "why me",
    "it keeps happening",
    "i can't cope",
    "i feel worse"]


def choose_response(category):

    # Pick a random response and suggestion
    response = random.choice(responses_data[category]["responses"])
    suggestion = random.choice(responses_data[category]["suggestions"])

    return response, suggestion


def is_urgent(message):

    message = message.lower().strip()

    for phrase in urgent_keywords:
        if phrase in message:
            return True

    return False


def is_follow_up(message):

    message = message.lower().strip()

    return message in follow_up_phrases


def predict_category(message):

    # Convert the user's message using the same vectorizer
    message_vector = vectorizer.transform([message])

    prediction = model.predict(message_vector)[0]
    probabilities = model.predict_proba(message_vector)[0]

    # Highest probability becomes confidence score
    confidence = max(probabilities) * 100

    return prediction, confidence


def explain_confidence(confidence):

    if confidence >= 35:
        return "High confidence"

    elif confidence >= 25:
        return "Medium confidence"

    else:
        return "Low confidence - the chatbot may be unsure"


print("AI Student Support Chatbot")
print("Type 'exit' to quit.\n")


# Remember the previous category for follow-up messages
last_category = None


while True:

    user_input = input("You: ").strip().lower()

    if user_input == "exit":
        print("Chatbot: Take care of yourself.")
        break

    # Urgent messages bypass the AI model
    if is_urgent(user_input):
        category = "urgent_support"
        confidence = 100.0

    # Keep follow-up messages in the same category
    elif last_category is not None and is_follow_up(user_input):
        category = last_category
        confidence = 85.0

    # Otherwise use the machine learning prediction
    else:
        category, confidence = predict_category(user_input)

    last_category = category

    response, suggestion = choose_response(category)

    confidence_explanation = explain_confidence(confidence)

    print(f"Chatbot: {response}")
    print(f"Suggested next step: {suggestion}")
    print(f"(Category: {category}, Confidence: {confidence:.1f}% - {confidence_explanation})\n")
