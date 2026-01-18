from transformers import Wav2Vec2ForCTC, Wav2Vec2Tokenizer
import torchaudio
from datasets import load_dataset

# Load the tokenizer and model
tokenizer = Wav2Vec2Tokenizer.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")

# Load your dataset
dataset = load_dataset("your_dataset_name")

# Preprocess the dataset
def preprocess_function(examples):
    audio_input = examples["audio"]  # Adjust based on your dataset structure
    audio_array = torchaudio.load(audio_input)["waveform"].squeeze(0).numpy()
    return tokenizer(audio_array, return_tensors="pt", padding=True)

tokenized_dataset = dataset.map(preprocess_function)

# Fine-tune the model
model.train()
