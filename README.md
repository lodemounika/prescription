# AI-Based Prescription Handwriting Recognition and Structured Medicine Data Extractor

Full pipeline: prescription word image → preprocessing → CRNN (CNN + Bi-LSTM) →
CTC decoding → fuzzy medicine matching → rule-based NLP → structured
prescription → Hugging Face chatbot (Streamlit).

## Folder structure

```
prescription-recognition-system/
├── data/
│   ├── load_dataset.py          # Loads the Kaggle dataset into (image_path, label) pairs
│   └── __init__.py
├── preprocessing/
│   └── image_preprocessing.py   # Grayscale, resize, pad, normalize a word-crop
├── model/
│   ├── crnn_model.py            # CRNN architecture (CNN + BiLSTM)
│   ├── train.py                 # Trains the CRNN with CTC loss
│   └── inference.py             # Loads a checkpoint, recognizes one word image
├── nlp/
│   ├── medicine_db.py           # Dataset-driven medicine DB + fuzzy matching
│   └── rule_based_nlp.py        # Regex extraction of dosage/frequency/duration
├── pipeline.py                  # Ties CRNN + fuzzy matching + NLP into one structured dict
├── chatbot/
│   ├── prompt_builder.py        # Builds the system prompt from structured data
│   ├── llm_client.py            # Hugging Face InferenceClient wrapper
│   └── validator.py             # Post-response safety/hallucination check
├── sample_data/
│   └── sample_prescription.json # Demo data so app.py runs without a trained model
├── app.py                       # Streamlit chatbot UI
├── requirements.txt
├── .env.example
└── README.md
```

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                # add your Hugging Face token
```

## 2. Get the dataset

Download the Kaggle **Doctor's Handwritten Prescription BD Dataset**
(78 medicine classes, 4,680 word images) and unzip it into a `data/` folder
at the project root, so you end up with `data/Training/Training/*.png`,
`data/training_labels.csv`, etc. (See the dataset-download steps you already
have; folder/file names can vary slightly by version - check what you got
and adjust `SPLIT_FOLDERS` in `data/load_dataset.py` if needed.)

```bash
kaggle datasets download -d mamun1113/doctors-handwritten-prescription-bd-dataset
unzip doctors-handwritten-prescription-bd-dataset.zip -d data/
```

## 3. Train the CRNN

```bash
python -m model.train
```

This builds a character-level vocabulary from the training labels, trains
with CTC loss, prints train/validation loss each epoch, and saves
`crnn_checkpoint.pth` in the project root.

## 4. Run inference on one word image

```bash
python -m model.inference crnn_checkpoint.pth path/to/word_crop.png
```

Prints the recognized text plus a confidence score.

## 5. Run the full pipeline (CRNN → fuzzy match → rule-based NLP)

Edit the example in `pipeline.py` to point at your own segmented word crops
and any recognized dosage/frequency/duration text for that line, then:

```bash
python pipeline.py
```

This prints a structured dict like:

```python
{
  "medicines": [
    {
      "medicine": "Napa",
      "generic_name": "Paracetamol",
      "dosage": "500 mg",
      "frequency": "Twice daily",
      "duration": "5 days",
      "confidence": "high"
    }
  ]
}
```

## 6. Run the chatbot

```bash
streamlit run app.py
```

By default `app.py` loads `sample_data/sample_prescription.json` so the
chatbot page works standalone. To use your real pipeline output instead,
replace that one block in `app.py`:

```python
# Replace this:
with open("sample_data/sample_prescription.json") as f:
    prescription = json.load(f)

# With this:
from pipeline import build_structured_prescription
prescription = build_structured_prescription(your_segmented_lines)
```

## How the two safety layers work

1. **Before the LLM answers** (`chatbot/prompt_builder.py`): the system
   prompt instructs the model to use only the extracted data and to flag
   anything marked low-confidence rather than guess.
2. **After the LLM answers** (`chatbot/validator.py`): a rule-based check
   re-reads the reply and overrides it if the model treats a low-confidence
   medicine as certain.

`pipeline.py` is what actually sets that `confidence` field, based on both
the CRNN's own confidence and whether fuzzy matching found a close enough
medicine name - so the whole chain, from handwriting to chatbot answer,
stays traceable back to how sure the system actually was.

## What's yours vs. the one external piece

**Your work:** image preprocessing, the CRNN (CNN + Bi-LSTM), CTC decoding,
fuzzy medicine matching, rule-based NLP, the structured-prescription
assembly, and the chatbot integration/UI.

**External component:** the Hugging Face open-source LLM used only for
natural-language conversation in the chatbot - it never touches recognition
or extraction.
