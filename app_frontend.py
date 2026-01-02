import streamlit as st
import requests

# Set up the page
st.set_page_config(page_title="Indian Language Translation", layout="centered")
st.title("Indian Language Neural Machine Translation (NMT)")

# Define languages and their corresponding codes
languages = {
    "English": "en",
    "Hindi": "hi",
    "Marathi": "mr"
}

supported_pairs = {
    ("en", "hi"),
    ("en", "mr"),
}

# Input text area for source text
source_text = st.text_area("Enter text to translate:")

# Dropdowns for language selection
source_lang = st.selectbox("Select Source Language", list(languages.keys()))
target_lang = st.selectbox("Select Target Language", list(languages.keys()))

# Function to call Flask backend for translation
def translate_text(source_text, source_lang, target_lang):
    url = "http://localhost:5000/translate"  
    payload = {
        "source_text": source_text,
        "source_lang": languages[source_lang],
        "target_lang": languages[target_lang]
    }

    try:
        print(url)
        response = requests.post(url, json=payload)
        response_data = response.json()
        if 'fine_tuned_translation' in response_data and 'google_translation' in response_data:
            return response_data['fine_tuned_translation'], response_data['google_translation']
        else:
            return "Error: Missing translation data", ""
    except Exception as e:
        return f"Error: {str(e)}"

# Handling the translation button click
if st.button("Translate"):
    if not source_text.strip():
        st.error("Please enter text to translate.")
    elif source_lang == target_lang:
        st.error("Source and target languages cannot be the same. Please select different languages.")
    elif (languages[source_lang], languages[target_lang]) not in supported_pairs:
        st.error(f"Translation from {source_lang} to {target_lang} is not supported.")
    else:
        with st.spinner("Translating... Please wait."):
            fine_tuned_translation, google_translation = translate_text(source_text, source_lang, target_lang)
            
            if "Error" in fine_tuned_translation:
                st.error(fine_tuned_translation)
            else:
                st.subheader("Translated Text")
                st.markdown(
                    f"""
                    <style>
                        .translation-box {{
                            background-color: #f0f2f6;
                            padding: 15px;
                            border-radius: 10px;
                            box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);
                            margin-bottom: 10px;
                        }}
                        .translation-title {{
                            font-weight: bold;
                            color: #333;
                        }}
                        .translation-text {{
                            font-size: 16px;
                            color: #444;
                        }}
                    </style>
                    <div class="translation-box">
                        <p class="translation-title">Fine-tuned Translation:</p>
                        <p class="translation-text">{fine_tuned_translation}</p>
                    </div>
                    <div class="translation-box">
                        <p class="translation-title">Google Translation:</p>
                        <p class="translation-text">{google_translation}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
