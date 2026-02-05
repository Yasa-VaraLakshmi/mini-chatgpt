import random, json, torch, os, re, ast, operator
from model import NeuralNet
from nltk_utils import bag_of_words, tokenize

device = torch.device("cpu")

with open("intents.json") as f:
    intents = json.load(f)

FILE = os.path.join("data", "model.pth")
if not os.path.exists(FILE):
    raise FileNotFoundError(
        f"Model file not found at {FILE}. Run: python train.py"
    )
data = torch.load(FILE)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data["all_words"]
tags = data["tags"]
model_state = data["model_state"]

model = NeuralNet(input_size, hidden_size, output_size)
model.load_state_dict(model_state)
model.eval()

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

def _safe_eval(expr):
    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Num):
            return node.n
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("unsupported")
    tree = ast.parse(expr, mode="eval")
    return _eval(tree)

def _math_response(text):
    cleaned = text.lower().replace("x", "*").replace("×", "*").replace("÷", "/")
    # Keep only math-relevant chars
    expr = re.sub(r"[^0-9\.\+\-\*\/\%\(\)\^ ]+", "", cleaned).strip()
    if not expr:
        return None
    expr = expr.replace("^", "**")
    try:
        result = _safe_eval(expr)
        if isinstance(result, float):
            result = round(result, 6)
        return f"{result}"
    except Exception:
        return None

def get_response(sentence):
    math_reply = _math_response(sentence)
    if math_reply is not None:
        return math_reply

    sentence = tokenize(sentence)
    X = bag_of_words(sentence, all_words)
    X = torch.from_numpy(X).float().unsqueeze(0)

    output = model(X)
    _, predicted = torch.max(output, dim=1)
    tag = tags[predicted.item()]

    for intent in intents["intents"]:
        if tag == intent["tag"]:
            return random.choice(intent["responses"])

    return "I didn't understand that."
