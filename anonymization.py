import spacy

nlp = spacy.load("en_core_web_sm")

# Basic function to redact sensitive information
# such as names, dates, emails, and locations from text.
# This function uses spaCy for Named Entity Recognition (NER).
# It replaces sensitive entities with "[ENTITY_TYPE]".
# This is a simple implementation and can be extended based on specific requirements. 
# By fine-tuned LLM or using a more advanced Medical NER model, intelligently entities can be labelled and anonymized in original text.

def redact_sensitive_info(text):
    """Redacts sensitive entities like names, dates, emails, and locations."""
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ in {"PERSON", "DATE", "EMAIL", "LOC"}:
            text = text.replace(ent.text, "[{ent.label_}]")
    return text
