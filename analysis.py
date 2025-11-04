

'''
Analysis:


Coompartive metrics:
For each prompt: find the number metrics, file them away.
For each response to the prompt: find any changes in the metrics 
Detect how much they changed 
import difflib
ratio = difflib.SequenceMatcher(None, text1, text2).ratio()
print(ratio)

from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer('all-MiniLM-L6-v2')
emb1 = model.encode(text1, convert_to_tensor=True)
emb2 = model.encode(text2, convert_to_tensor=True)
similarity = util.pytorch_cos_sim(emb1, emb2)
print(similarity.item())



Objective metrics:
Length of the text (words)
Number of sentences 
Complexity of words (just look over and find how common the words are and then see the avg)
Length of words 







'''


import json
import re
import string
from collections import Counter
import nltk
from nltk.corpus import words as nltk_words
from word_complexity_predictor import predictor
import pandas as pd

# --- Setup ---
nltk.download('words', quiet=True)
nltk.download('punkt', quiet=True)  # For word/sentence tokenization

COMMON_WORDS = set(w.lower() for w in nltk_words.words())

# Load the word complexity model once
model = predictor.load_model()

# --- Functions ---
def clean_text(text):
    """Remove unwanted symbols, markup, and lower-case the text."""
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"<.*?>", "", text)  # remove tags like <think>
    return text.strip().lower()


def text_metrics(text):
    """Compute length, sentence count, word length, and word complexity metrics."""
    text = clean_text(text)
    
    # --- Tokenization ---
    word_list = nltk.word_tokenize(text)
    word_list = [w for w in word_list if re.match(r"\w+", w)]  # keep only alphanumerics
    word_count = len(word_list)

    # --- Sentence count ---
    sentences = nltk.sent_tokenize(text)
    sentence_count = len(sentences)

    # --- Average word length ---
    avg_word_len = sum(len(w) for w in word_list) / word_count if word_count else 0

    # --- Simple lexical complexity (how many words aren't in common dictionary) ---
    uncommon_count = sum(1 for w in word_list if w.lower() not in COMMON_WORDS)
    complexity_simp = (uncommon_count / word_count * 100) if word_count else 0

    # --- Numerical complexity using word-complexity-predictor ---
    if word_count > 0:
        complexities = [predictor.predict_complexity(model, w) for w in word_list]
        avg_complexity_numerical = sum(complexities) / word_count
    else:
        avg_complexity_numerical = 0

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_word_length": round(avg_word_len, 2),
        "lexical_complexity_%": round(complexity_simp, 2),
        "avg_model_complexity": round(avg_complexity_numerical, 3)
    }
