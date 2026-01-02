from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import requests
import sacrebleu

app = Flask(__name__)


fine_tuned_models = {
    "en-hi": "./fine_tuned_models/fine_tuned_en_hi",  
    "en-mr": "./fine_tuned_models/fine_tuned_en_mr"  
}

# Function to load the tokenizer and model for the selected language pair
def load_model_for_pair(source_lang, target_lang):
    model_name = fine_tuned_models.get(f"{source_lang}-{target_lang}")
    if not model_name:
        raise ValueError(f"Translation pair {source_lang}-{target_lang} is not supported.")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

# Function to perform translation
def translate_text(source_text, source_lang, target_lang):
    if not source_text.strip():
        return "Please enter text to translate."

    tokenizer, model = load_model_for_pair(source_lang, target_lang)

    inputs = tokenizer(source_text, return_tensors="pt", truncation=True, padding=True, max_length=256)

    translated_tokens = model.generate(**inputs, max_length=256)

    translated_text = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
    return translated_text

def google_translate(text, src_lang, tgt_lang):
    """Translates text using Google Translate API."""
    url = "https://translate.googleapis.com/translate_a/single?client=gtx&sl={}&tl={}&dt=t&q={}".format(
        src_lang, tgt_lang, text
    )
    try:
        response = requests.get(url)
        response.raise_for_status()
        result = response.json()[0][0][0]
        return result
    except requests.exceptions.RequestException as e:
        print(f"Error calling Google Translate API: {e}")
        return "Error: Google Translate API failed."

def evaluate_translation(reference, candidate):
    """Evaluates translation using SacreBLEU."""
    bleu = sacrebleu.corpus_bleu([candidate], [[reference]])
    return {"sacrebleu": bleu.score}

@app.route('/translate', methods=['POST'])
def translate():
    data = request.json
    source_text = data.get("source_text")
    source_lang = data.get("source_lang")
    target_lang = data.get("target_lang")
    reference = data.get("reference", None)

    if not source_text.strip():
        return jsonify({"error": "Please enter text to translate."})

    try:
        translated_text = translate_text(source_text, source_lang, target_lang)
        google_translation = google_translate(source_text, source_lang, target_lang)
        results = {"fine_tuned_translation": translated_text, "google_translation": google_translation}

        if reference:
            fine_tuned_evaluation = evaluate_translation(reference, translated_text)
            google_evaluation = evaluate_translation(reference, google_translation)
            results["fine_tuned_evaluation"] = fine_tuned_evaluation
            results["google_evaluation"] = google_evaluation
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True)
