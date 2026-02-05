import numpy as np
import nltk
from nltk.stem.porter import PorterStemmer

stemmer = PorterStemmer()
nltk.download("punkt", quiet=True)

# tokenize sentence into words
def tokenize(sentence):
    return nltk.word_tokenize(sentence)

# stem words
def stem(word):
    return stemmer.stem(word.lower())

# bag of words
def bag_of_words(tokenized_sentence, words):
    sentence_words = [stem(word) for word in tokenized_sentence]
    bag = np.zeros(len(words), dtype=np.float32)

    for idx, w in enumerate(words):
        if w in sentence_words:
            bag[idx] = 1

    return bag

