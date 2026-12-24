import nltk

resources = [
    "punkt",
    "punkt_tab",
    "wordnet",
    "omw-1.4",
    "sentiwordnet",
    "averaged_perceptron_tagger_eng"
]

for resource in resources:
    nltk.download(resource, raise_on_error=True)

print("All required NLTK resources downloaded.")