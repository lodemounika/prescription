"""
pipeline.py
-----------
Ties the whole system together:

    word image -> CRNN inference -> fuzzy medicine matching
                -> rule-based NLP (dosage/frequency/duration)
                -> structured prescription dict
                -> ready for the chatbot's prompt_builder

Assumes your existing image-preprocessing/segmentation step has already
split a full prescription photo into per-line word crops - this module
picks up from there (per the project spec: don't redesign that part).
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model.inference import load_model, recognize_word
from nlp.medicine_db import fuzzy_match_medicine
from nlp.rule_based_nlp import parse_prescription_line

CHECKPOINT_PATH = "crnn_checkpoint.pth"


def process_prescription_line(medicine_crop_path: str, rest_of_line_text: str, model, idx_to_char, device) -> dict:
    """
    medicine_crop_path: path to the segmented word-image for just the
                         medicine name.
    rest_of_line_text:  already-recognized text for the rest of that line
                         (dosage/frequency/duration). If your existing
                         pipeline recognizes a whole line as one string,
                         pass that string here instead of re-running CRNN.
    """
    recognition = recognize_word(medicine_crop_path, model, idx_to_char, device)
    match = fuzzy_match_medicine(recognition["text"])
    fields = parse_prescription_line(rest_of_line_text)

    # Confidence is "high" only if BOTH the CRNN and the fuzzy match were
    # confident - either one being shaky makes the whole entry low-confidence,
    # which is what tells the chatbot to caveat it later.
    overall_confidence = "high" if (recognition["confidence"] > 0.6 and match["confidence"] == "high") else "low"

    return {
        "medicine": match["matched_name"],
        "generic_name": match["generic_name"],
        "dosage": fields["dosage"],
        "frequency": fields["frequency"],
        "duration": fields["duration"],
        "confidence": overall_confidence,
    }


def build_structured_prescription(lines: list) -> dict:
    """
    lines: list of (medicine_crop_path, rest_of_line_text) tuples - one
    per prescribed medicine line.
    """
    model, idx_to_char, device = load_model(CHECKPOINT_PATH)
    medicines = [
        process_prescription_line(crop_path, rest_text, model, idx_to_char, device)
        for crop_path, rest_text in lines
    ]
    return {"medicines": medicines}


if __name__ == "__main__":
    # Example - replace with your actual segmented crops and recognized text.
    example_lines = [
        ("sample_data/example_word_crop.png", "500 mg BD 5 days"),
    ]
    result = build_structured_prescription(example_lines)
    print(result)
