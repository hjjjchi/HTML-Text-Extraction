from tagger import CustomPOSTagger
from hazm import WordTokenizer, Normalizer

class PersianPOSTagger:
    def __init__(self, model_path='custom_pos_model.joblib'):
        self.normalizer = Normalizer()
        self.tokenizer = WordTokenizer()
        self.tagger = CustomPOSTagger()
        self.tagger.load(model_path)

    def predict(self, text):
        normalized_text = self.normalizer.normalize(text)
        tokens = self.tokenizer.tokenize(normalized_text)
        tags = self.tagger.tag(tokens)
        return list(zip(tokens, tags))

if __name__ == "__main__":
    # Note: Ensure the model is trained by running train_model.py first
    try:
        pos_tagger = PersianPOSTagger()
        test_text = "او به پارک می‌رود."
        results = pos_tagger.predict(test_text)
        print(f"Text: {test_text}")
        print(f"Tagged: {results}")
    except FileNotFoundError:
        print("Error: custom_pos_model.joblib not found. Please run 'python train_model.py' first.")
