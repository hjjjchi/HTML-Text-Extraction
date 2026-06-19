from tagger import CustomPOSTagger
from data import train_data

def train():
    print("Training model...")
    tagger = CustomPOSTagger()
    tagger.train(train_data)
    tagger.save('custom_pos_model.joblib')
    print("Model saved to custom_pos_model.joblib")

if __name__ == "__main__":
    train()
