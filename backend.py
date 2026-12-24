
import os
from pathlib import Path

PROJECT_PATH = Path(__file__).resolve().parent
os.chdir(PROJECT_PATH)


# Source cell 301

import os

import json

import joblib

import numpy as np

import pandas as pd

import torch

import tensorflow as tf

from gensim.models import Word2Vec

from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_nb = joblib.load('naive_bayes_model.pkl')

tfidf = joblib.load('tfidf_vectorizer.pkl')

word2vec_model = Word2Vec.load('word2vec.model')

model_lstm = tf.keras.models.load_model('lstm_word2vec_model.keras', compile=False)

with open('lstm_word_to_index.json', 'r') as f:
    lstm_word_to_index = json.load(f)

LSTM_MAX_LEN = model_lstm.input_shape[1]

bert_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

bert_tokenizer = AutoTokenizer.from_pretrained('distilbert_sentiment_model')

model_bert = AutoModelForSequenceClassification.from_pretrained('distilbert_sentiment_model').to(bert_device)

model_bert.eval()

BERT_MAX_LEN = 256

# Source cell 302

from scipy.sparse import load_npz

train_df = pd.read_csv('train_privacy_protected.csv')

val_df = pd.read_csv('validation_privacy_protected.csv')

test_df = pd.read_csv('test_privacy_protected.csv')

rag_tfidf_vectorizer = joblib.load('rag_tfidf_vectorizer.pkl')

rag_tfidf_matrix = load_npz('rag_tfidf_matrix.npz')

rag_w2v_matrix = np.load('rag_word2vec_matrix.npy')

predictions_df = pd.read_csv('predictions.csv')

retrieval_df = pd.read_csv('retrieval.csv')

split_ids_df = pd.read_csv('split_ids.csv')

with open('qa_eval.json', 'r') as f:
    qa_eval = json.load(f)

with open('answers.json', 'r') as f:
    saved_answers = json.load(f)

# Source cell 303

import re

import nltk

import spacy

from nltk.tokenize import word_tokenize

from tensorflow.keras.preprocessing.sequence import pad_sequences

nlp = spacy.load('en_core_web_sm')

def clean_text(text):
    text = str(text).lower()
    text = re.sub('<.*?>', '', text)
    text = re.sub('\\s+', ' ', text)
    return text.strip()

def review_to_sequence(text):
    tokens = word_tokenize(str(text).lower())
    return [lstm_word_to_index.get(token, 1) for token in tokens]

rag_corpus_df = train_df[['review_id', 'privacy_review', 'sentiment']].copy().reset_index(drop=True)

rag_corpus_df['rag_text'] = rag_corpus_df['privacy_review'].apply(clean_text)

rag_index_ids = pd.read_csv('rag_index_review_ids.csv')

assert rag_corpus_df['review_id'].tolist() == rag_index_ids['review_id'].tolist()

assert len(rag_corpus_df) == rag_tfidf_matrix.shape[0]

assert len(rag_corpus_df) == rag_w2v_matrix.shape[0]

# Source cell 305

from nltk.corpus import sentiwordnet as swn

from nltk.corpus import wordnet

from nltk.stem import WordNetLemmatizer

from nltk import pos_tag

from functools import lru_cache

lexicon_lemmatizer = WordNetLemmatizer()

def lexicon_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    return None

@lru_cache(maxsize=100000)
def get_word_sentiment(word, tag):
    wn_tag = lexicon_wordnet_pos(tag)
    if wn_tag is None:
        return 0.0
    lemma = lexicon_lemmatizer.lemmatize(word.lower(), wn_tag)
    synsets = list(swn.senti_synsets(lemma, wn_tag))
    if not synsets:
        return 0.0
    return synsets[0].pos_score() - synsets[0].neg_score()

negation_words = {'not', 'no', 'never', 'neither', 'nor', "n't", 'cannot', 'hardly', 'barely', 'without'}

negation_boundaries = {'.', ',', '!', '?', ';', ':', 'but', 'however', 'although', 'yet'}

NEGATION_WINDOW = 3

def score_tagged_review(tagged_tokens, use_negation=True):
    scores = []
    remaining = 0
    for word, tag in tagged_tokens:
        word = word.lower()
        if word in negation_boundaries:
            remaining = 0
            continue
        if use_negation and word in negation_words:
            remaining = NEGATION_WINDOW
            continue
        score = get_word_sentiment(word, tag)
        if use_negation and remaining > 0:
            score = -score
        if score != 0:
            scores.append(score)
        if remaining > 0 and word.isalnum():
            remaining -= 1
    return float(np.mean(scores)) if scores else 0.0

def lexicon_predict(text, threshold=0.0, use_negation=True):
    tokens = word_tokenize(str(text))
    tagged_tokens = pos_tag(tokens)
    score = score_tagged_review(tagged_tokens, use_negation)
    label = 'positive' if score > threshold else 'negative'
    return (label, score)

with open('lexicon_config.json', 'r') as f:
    lexicon_config = json.load(f)

best_lexicon_threshold = float(lexicon_config['threshold'])

NEGATION_WINDOW = lexicon_config['negation_window']

negation_words = set(lexicon_config['negation_words'])

negation_boundaries = set(lexicon_config['negation_boundaries'])

# Source cell 306

import re

email_pattern = re.compile('\\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}\\b')

phone_pattern = re.compile('(?<!\\w)\\+?\\d(?:[\\s().-]?\\d){9,14}(?!\\w)')

def detect_pii(text):
    text = str(text)
    detected = []
    for match in email_pattern.finditer(text):
        detected.append({'text': match.group(), 'type': 'EMAIL', 'start': match.start(), 'end': match.end()})
    for match in phone_pattern.finditer(text):
        detected.append({'text': match.group(), 'type': 'PHONE', 'start': match.start(), 'end': match.end()})
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ == 'PERSON':
            detected.append({'text': ent.text, 'type': 'PERSON', 'start': ent.start_char, 'end': ent.end_char})
    detected.sort(key=lambda x: (0 if x['type'] in ['EMAIL', 'PHONE'] else 1, x['start'], -(x['end'] - x['start'])))
    filtered = []
    for item in detected:
        if not any((item['start'] < existing['end'] and item['end'] > existing['start'] for existing in filtered)):
            filtered.append(item)
    return sorted(filtered, key=lambda x: x['start'])

def mask_pii(text):
    text = str(text)
    detected = detect_pii(text)
    masked_text = text
    for item in sorted(detected, key=lambda x: x['start'], reverse=True):
        masked_text = masked_text[:item['start']] + '[' + item['type'] + ']' + masked_text[item['end']:]
    return (masked_text, detected)

def protect_input(user_text):
    return mask_pii(user_text)[0]

def protect_output(generated_text):
    return mask_pii(generated_text)[0]

# Source cell 307

from sklearn.metrics.pairwise import cosine_similarity

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def retrieve_tfidf(question, k=5):
    protected_question = protect_input(question)
    cleaned_question = clean_text(protected_question)
    question_vector = rag_tfidf_vectorizer.transform([cleaned_question])
    similarities = cosine_similarity(question_vector, rag_tfidf_matrix).flatten()
    top_indices = np.argsort(-similarities, kind='stable')[:k]
    results = rag_corpus_df.iloc[top_indices].copy()
    results['similarity_score'] = similarities[top_indices]
    results.insert(0, 'rank', range(1, len(results) + 1))
    return results[['rank', 'review_id', 'rag_text', 'sentiment', 'similarity_score']].reset_index(drop=True)

rag_idf_weights = dict(zip(rag_tfidf_vectorizer.get_feature_names_out(), rag_tfidf_vectorizer.idf_))

rag_embedding_stopwords = set(ENGLISH_STOP_WORDS) - {'not', 'no', 'never', 'without'}

def rag_document_embedding(text):
    tokens = word_tokenize(str(text).lower())
    vectors = []
    weights = []
    for token in tokens:
        if token in rag_embedding_stopwords:
            continue
        if token in word2vec_model.wv:
            vectors.append(word2vec_model.wv[token])
            weights.append(rag_idf_weights.get(token, 1.0))
    if not vectors:
        return np.zeros(word2vec_model.vector_size, dtype=np.float32)
    return np.average(vectors, axis=0, weights=weights).astype(np.float32)

def retrieve_word2vec(question, k=5):
    protected_question = protect_input(question)
    cleaned_question = clean_text(protected_question)
    question_vector = rag_document_embedding(cleaned_question).reshape(1, -1)
    similarities = cosine_similarity(question_vector, rag_w2v_matrix).flatten()
    top_indices = np.argsort(-similarities, kind='stable')[:k]
    results = rag_corpus_df.iloc[top_indices].copy()
    results['similarity_score'] = similarities[top_indices]
    results.insert(0, 'rank', range(1, len(results) + 1))
    return results[['rank', 'review_id', 'rag_text', 'sentiment', 'similarity_score']].reset_index(drop=True)

# Source cell 308

import torch

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from nltk.tokenize import sent_tokenize

from nltk.stem import PorterStemmer

RAG_GENERATOR_NAME = 'google/flan-t5-base'

rag_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

rag_generator_tokenizer = AutoTokenizer.from_pretrained(RAG_GENERATOR_NAME)

rag_generator_model = AutoModelForSeq2SeqLM.from_pretrained(RAG_GENERATOR_NAME).to(rag_device)

rag_generator_model.eval()

RAG_MAX_INPUT_LENGTH = 512

RAG_MAX_NEW_TOKENS = 100

RAG_ABSTENTION_MESSAGE = 'I could not find sufficient evidence in the retrieved reviews to answer this question.'

rag_stemmer = PorterStemmer()

rag_stopwords = set(ENGLISH_STOP_WORDS) - {'not', 'no', 'never', 'without'}

rag_generic_words = {'movie', 'movies', 'film', 'films', 'review', 'reviews', 'reviewer', 'reviewers', 'viewer', 'viewers', 'people', 'say', 'think', 'feel', 'describe', 'tell', 'mention', 'make', 'makes'}

def get_content_words(text):
    words = re.findall('\\b[a-zA-Z]+\\b', text.lower())
    return {word for word in words if word not in rag_stopwords}

def get_question_keywords(question):
    words = get_content_words(question) - rag_generic_words
    return {rag_stemmer.stem(word) for word in words}

def select_supporting_sentences(question, retrieved_reviews):
    protected_question, _ = mask_pii(question)
    question_keywords = get_question_keywords(protected_question)
    if not question_keywords:
        return []
    supporting_evidence = []
    for _, row in retrieved_reviews.iterrows():
        if row['similarity_score'] <= 0:
            continue
        sentences = sent_tokenize(row['rag_text'])
        candidates = []
        for sentence in sentences:
            sentence_keywords = {rag_stemmer.stem(word) for word in get_content_words(sentence)}
            overlap = question_keywords & sentence_keywords
            if not overlap:
                continue
            score = len(overlap) / len(question_keywords)
            candidates.append((score, sentence))
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            supporting_evidence.append({'review_id': row['review_id'], 'evidence': candidates[0][1], 'similarity_score': float(row['similarity_score'])})
    return supporting_evidence

def generate_review_answer(question, evidence):
    protected_question, _ = mask_pii(question)
    question_keywords = get_question_keywords(protected_question)
    prompt = f"Extract a complete sentence or clause from the review that directly answers the question. Include the subject and the reviewer's opinion. Copy the relevant text exactly. If the question cannot be answered, respond with insufficient evidence.\n\nReview: {evidence}\n\nQuestion: {protected_question}\nAnswer:"
    inputs = rag_generator_tokenizer(prompt, return_tensors='pt', truncation=False).to(rag_device)
    if inputs['input_ids'].shape[1] > RAG_MAX_INPUT_LENGTH:
        return None
    with torch.inference_mode():
        outputs = rag_generator_model.generate(**inputs, max_new_tokens=RAG_MAX_NEW_TOKENS, num_beams=4, do_sample=False)
    answer = rag_generator_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    if not answer or 'insufficient evidence' in answer.lower():
        return None
    normalized_answer = ' '.join(answer.lower().split()).strip('"\'.')
    normalized_evidence = ' '.join(evidence.lower().split())
    if normalized_answer not in normalized_evidence:
        return None
    answer_keywords = {rag_stemmer.stem(word) for word in get_content_words(answer)}
    if not question_keywords & answer_keywords:
        return None
    return answer

def generate_final_rag_answer(question, retriever='tfidf', k=5):
    if retriever == 'tfidf':
        retrieved_reviews = retrieve_tfidf(question, k=k)
    elif retriever == 'word2vec':
        retrieved_reviews = retrieve_word2vec(question, k=k)
    else:
        raise ValueError('Invalid retriever')
    supporting_evidence = select_supporting_sentences(question, retrieved_reviews)
    answer_parts = []
    cited_review_ids = []
    seen_answers = set()
    for item in supporting_evidence:
        extracted_answer = generate_review_answer(question, item['evidence'])
        if extracted_answer is None:
            continue
        protected_answer, _ = mask_pii(extracted_answer)
        normalized = protected_answer.lower().strip()
        if normalized in seen_answers:
            continue
        seen_answers.add(normalized)
        review_id = item['review_id']
        answer_parts.append(f'"{protected_answer}" [{review_id}]')
        cited_review_ids.append(review_id)
    if not answer_parts:
        return {'answer': RAG_ABSTENTION_MESSAGE, 'cited_review_ids': [], 'abstained': True}
    final_answer = 'According to the retrieved reviews, ' + '; '.join(answer_parts) + '.'
    final_answer, _ = mask_pii(final_answer)
    return {'answer': final_answer, 'cited_review_ids': cited_review_ids, 'abstained': False}

# Source cell 310

def predict_bias_sentiment(text, model_name):
    cleaned_text = clean_text(text)
    if model_name == 'Lexicon':
        label, score = lexicon_predict(cleaned_text, threshold=best_lexicon_threshold)
        return (label, float(score))
    elif model_name == 'Naive Bayes':
        features = tfidf.transform([cleaned_text])
        prediction = model_nb.predict(features)[0]
        positive_index = list(model_nb.classes_).index(1)
        score = model_nb.predict_proba(features)[0][positive_index]
        label = 'positive' if prediction == 1 else 'negative'
        return (label, float(score))
    elif model_name == 'LSTM':
        sequence = pad_sequences([review_to_sequence(cleaned_text)], maxlen=LSTM_MAX_LEN, padding='post', truncating='post')
        score = float(model_lstm.predict(sequence, verbose=0)[0][0])
        label = 'positive' if score >= 0.5 else 'negative'
        return (label, score)
    elif model_name == 'DistilBERT':
        inputs = bert_tokenizer(cleaned_text, return_tensors='pt', truncation=True, max_length=BERT_MAX_LEN).to(bert_device)
        with torch.inference_mode():
            logits = model_bert(**inputs).logits
            probabilities = torch.softmax(logits, dim=1)
        score = probabilities[0][1].item()
        prediction = probabilities.argmax(dim=1).item()
        label = 'positive' if prediction == 1 else 'negative'
        return (label, score)
    else:
        raise ValueError('Invalid model name')