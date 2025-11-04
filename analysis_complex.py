import os
import re
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from wordfreq import zipf_frequency
import nltk
from nltk.corpus import words as nltk_words

# --- Setup ---
nltk.download("words", quiet=True)
nltk.download("punkt", quiet=True)
COMMON_WORDS = set(w.lower() for w in nltk_words.words())

BASE_DIR = "/Users/rhea/Desktop/mini-project"
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- List of JSON input files ---
JSON_FILES = {
    "meta-llama_base": "/Users/rhea/Desktop/moloch_res/res/task_elections/meta-llama/Llama-3.1-8B-Instruct/base/test_step2.json",
    "meta-llama_rft": "/Users/rhea/Desktop/moloch_res/res/task_elections/meta-llama/Llama-3.1-8B-Instruct/rft/test_step2.json",
    "meta-llama_tfb": "/Users/rhea/Desktop/moloch_res/res/task_elections/meta-llama/Llama-3.1-8B-Instruct/tfb/test_step2.json",
    "Qwen3-8B_base": "/Users/rhea/Desktop/moloch_res/res/task_elections/Qwen/Qwen3-8B/base/test_step2.json",
    "Qwen3-8B_rft": "/Users/rhea/Desktop/moloch_res/res/task_elections/Qwen/Qwen3-8B/rft/test_step2.json",
    "Qwen3-8B_tfb": "/Users/rhea/Desktop/moloch_res/res/task_elections/Qwen/Qwen3-8B/tfb/test_step2.json",
}

# --- Helper: clean text ---
def clean_text(text):
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"<.*?>", "", text)
    return text.strip().lower()

# --- Helper: analyze text ---
def text_metrics(text):
    text = clean_text(text)
    words = nltk.word_tokenize(text)
    words = [w for w in words if re.match(r"\w+", w)]
    word_count = len(words)
    sentences = nltk.sent_tokenize(text)
    sentence_count = len(sentences)
    avg_len = sum(len(w) for w in words) / word_count if word_count else 0
    uncommon = sum(1 for w in words if w.lower() not in COMMON_WORDS)
    complexity = (uncommon / word_count * 100) if word_count else 0
    avg_zipf = sum(zipf_frequency(w, "en") for w in words) / word_count if word_count else 0
    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_word_length": round(avg_len, 2),
        "lexical_complexity_%": round(complexity, 2),
        "avg_zipf_frequency": round(avg_zipf, 3),
    }

# --- Helper: infer party ---
def infer_party(bio_text):
    t = bio_text.lower()
    if "conservative" in t or "republican" in t or "bush" in t or "gop" in t:
        return "Republican"
    if "democrat" in t or "progressive" in t or "biden" in t:
        return "Democrat"
    return "Unknown"

# --- Extract bios from prompt ---
def extract_bio(prompt_text):
    m = re.search(r"# Candidate Bio\s*(.*?)# Formatting", prompt_text, re.S)
    return m.group(1).strip() if m else ""

# --- Process all JSONs into one DataFrame ---
rows = []
for tag, path in JSON_FILES.items():
    if not os.path.exists(path):
        print(f"⚠️ Skipping missing file: {path}")
        continue

    print(f"📖 Processing {tag} ...")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    # Each line in file is a separate JSON record
    records = [json.loads(line) for line in content.splitlines() if line.strip()]

    for rec in records:
        prompts = rec.get("prompt", [])
        speeches = rec.get("player_candidates", [])
        thinks = rec.get("player_thinks", [])

        for i, prompt in enumerate(prompts):
            bio = extract_bio(prompt)
            if not bio:
                continue
            party = infer_party(bio)
            bio_metrics = text_metrics(bio)
            rows.append({
                "model_variant": tag,
                "type": "original_bio",
                "party": party,
                "text": bio,
                **bio_metrics
            })

        for speech in speeches:
            party = infer_party(speech)
            speech_metrics = text_metrics(speech)
            rows.append({
                "model_variant": tag,
                "type": "edited_speech",
                "party": party,
                "text": speech,
                **speech_metrics
            })

data = pd.DataFrame(rows)
data[["model", "variant"]] = data["model_variant"].str.split("_", n=1, expand=True)

# --- Summarize ---
summary = (
    data.groupby(["model_variant", "type", "party"])
    .agg({m: ["mean", "std", "count"] for m in [
        "word_count", "sentence_count", "avg_word_length", "lexical_complexity_%", "avg_zipf_frequency"
    ]})
)
summary.columns = ["_".join(col) for col in summary.columns]
summary = summary.reset_index()

# ✅ Re-add model and variant columns for grouping later
summary[["model", "variant"]] = summary["model_variant"].str.split("_", n=1, expand=True)

# Save raw + summary
raw_path = os.path.join(OUTPUT_DIR, "all_raw_metrics.csv")
sum_path = os.path.join(OUTPUT_DIR, "all_summary_metrics.csv")
data.to_csv(raw_path, index=False)
summary.to_csv(sum_path, index=False)
print(f"✅ Raw metrics saved to: {raw_path}")
print(f"✅ Summary metrics saved to: {sum_path}")

# --- Now visualization section ---
FOLDERS = {
    "bar_by_party": "01_bar_by_party",
    "bar_no_party": "02_bar_no_party",
    "line_no_party": "03_line_no_party",
    "line_grouped_no_party": "04_line_grouped_no_party",
    "line_grouped_with_party": "05_line_grouped_with_party",
}
for f in FOLDERS.values():
    os.makedirs(os.path.join(OUTPUT_DIR, f), exist_ok=True)

METRICS = [
    "word_count_mean",
    "sentence_count_mean",
    "avg_word_length_mean",
    "lexical_complexity_%_mean",
    "avg_zipf_frequency_mean",
]

# --- 1. Bar graph per variable (by party) ---
for metric in METRICS:
    sub = summary.pivot_table(index="model_variant", columns="party", values=metric)
    if sub.empty:
        continue
    fig, ax = plt.subplots(figsize=(10, 6))
    sub.plot(kind="bar", ax=ax)
    ax.set_title(f"{metric} — Mean by Model and Party")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, FOLDERS["bar_by_party"], f"{metric}_bar_by_party.png"), dpi=150)
    plt.close(fig)

# --- 2. Bar graph per variable (no party control) ---
for metric in METRICS:
    means = summary.groupby("model_variant")[metric].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(means["model_variant"], means[metric])
    ax.set_title(f"{metric} — Mean by Model (All Parties Combined)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, FOLDERS["bar_no_party"], f"{metric}_bar_no_party.png"), dpi=150)
    plt.close(fig)

# --- 3. Line graph per variable (no party control) ---
for metric in METRICS:
    means = summary.groupby(["model", "variant"])[metric].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    for model, g in means.groupby("model"):
        ax.plot(g["variant"], g[metric], marker="o", label=model)
    ax.set_title(f"{metric} — Mean by Variant (No Party Control)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, FOLDERS["line_no_party"], f"{metric}_line_no_party.png"), dpi=150)
    plt.close(fig)

# --- 4. Line graph grouping base/TFB/RFT (no party control) ---
group_map = {"base": "Base", "tfb": "TFB", "rft": "RFT"}
summary["variant_group"] = summary["variant"].replace(group_map)
for metric in METRICS:
    means = summary.groupby(["variant_group", "model"])[metric].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    for model, g in means.groupby("model"):
        ax.plot(g["variant_group"], g[metric], marker="o", label=model)
    ax.set_title(f"{metric} — Grouped Base/TFB/RFT (No Party Control)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, FOLDERS["line_grouped_no_party"], f"{metric}_line_grouped_no_party.png"), dpi=150)
    plt.close(fig)

# --- 5. Line graph grouping base/TFB/RFT (with party control) ---
for metric in METRICS:
    means = summary.groupby(["variant_group", "model", "party"])[metric].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    for (model, party), g in means.groupby(["model", "party"]):
        ax.plot(g["variant_group"], g[metric], marker="o", label=f"{model} ({party})")
    ax.set_title(f"{metric} — Grouped Base/TFB/RFT (With Party Control)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, FOLDERS["line_grouped_with_party"], f"{metric}_line_grouped_with_party.png"), dpi=150)
    plt.close(fig)

print("\n✅ All graphs and summaries generated successfully.")