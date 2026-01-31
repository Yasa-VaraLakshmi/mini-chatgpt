import json

intents = {"intents": []}

# Greetings
greetings = ["Hi", "Hello", "Hey"]
intents["intents"].append({
    "tag": "greetings",
    "patterns": greetings*50,
    "responses": ["Hello! How can I help you today?", "Hi there!"]
})

# Farewells
farewells = ["Bye", "Goodbye", "See you later"]
intents["intents"].append({
    "tag": "farewell",
    "patterns": farewells*50,
    "responses": ["Goodbye! Have a great day!", "See you later!"]
})

# Common questions
common_questions = ["How are you?", "What's your name?", "Who created you?", "Tell me a joke"]
intents["intents"].append({
    "tag": "common_questions",
    "patterns": common_questions*50,
    "responses": ["I'm just a chatbot, but I'm here to help you!"]
})

# AI/ML/Python
ai_patterns = ["What is AI?", "Explain AI", "Define AI"]
intents["intents"].append({"tag":"ai","patterns":ai_patterns*50,"responses":["Artificial Intelligence (AI) is the simulation of human intelligence by machines."]})

ml_patterns = ["What is ML?", "Explain ML", "Define ML"]
intents["intents"].append({"tag":"machine_learning","patterns":ml_patterns*50,"responses":["Machine Learning (ML) is a subset of AI where systems learn from data."]})

python_patterns = ["What is Python?", "Explain Python", "Define Python"]
intents["intents"].append({"tag":"python","patterns":python_patterns*50,"responses":["Python is a high-level programming language known for simplicity."]})

# Basic math
math_patterns = []
for a in range(0, 10):
    for b in range(1, 10):
        math_patterns.append(f"{a}+{b}")
        math_patterns.append(f"{a}-{b}")
        math_patterns.append(f"{a}*{b}")
        math_patterns.append(f"{a}/{b}")

intents["intents"].append({
    "tag":"basic_math",
    "patterns": math_patterns,
    "responses":["I can solve basic math dynamically. Just type '2+3'."]
})

# Save JSON
with open("intents.json", "w", encoding="utf-8") as f:
    json.dump(intents, f, indent=2)

print("intents.json generated successfully!")
