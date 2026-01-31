from flask import Flask, request, jsonify, render_template
import torch
import json
import random
from model import NeuralNet
from utils import tokenize, bag_of_words
import re

app = Flask(__name__)

# Load trained model
data = torch.load("data/model.pth")
model = NeuralNet(len(data["all_words"]), 128, len(data["tags"]))
model.load_state_dict(data["model_state"])
model.eval()

all_words = data["all_words"]
tags = data["tags"]

with open("intents.json", encoding="utf-8") as f:
    intents = json.load(f)

# Check if input is math
def is_math_question(msg):
    return re.match(r'^[0-9+\-*/().\s%]+$', msg)

def solve_math(msg):
    try:
        return str(eval(msg))
    except:
        return "Cannot solve this expression."

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    msg = request.json["message"].strip()

    if is_math_question(msg):
        return jsonify({"reply": solve_math(msg)})

    X = bag_of_words(tokenize(msg), all_words)
    X = torch.from_numpy(X).unsqueeze(0)

    with torch.no_grad():
        output = model(X)
        _, predicted = torch.max(output, dim=1)
    tag = tags[predicted.item()]

    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return jsonify({"reply": random.choice(intent["responses"])})

    return jsonify({"reply": "Sorry, I don't know the answer."})

if __name__ == "__main__":
    app.run(debug=True)
