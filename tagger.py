import sklearn_crfsuite
from features import sent2features, sent2labels
import joblib

class CustomPOSTagger:
    def __init__(self):
        self.crf = sklearn_crfsuite.CRF(
            algorithm='lbfgs',
            c1=0.1,
            c2=0.1,
            max_iterations=100,
            all_possible_transitions=True
        )

    def train(self, train_sents):
        X_train = [sent2features(s) for s in train_sents]
        y_train = [sent2labels(s) for s in train_sents]
        self.crf.fit(X_train, y_train)

    def tag(self, tokens):
        # tokens is a list of words: ['من', 'به', 'مدرسه', 'می‌روم', '.']
        # We need to format it like a sentence without labels for sent2features
        sent = [(w, '') for w in tokens]
        features = sent2features(sent)
        return self.crf.predict_single(features)

    def save(self, filepath):
        joblib.dump(self.crf, filepath)

    def load(self, filepath):
        self.crf = joblib.load(filepath)
