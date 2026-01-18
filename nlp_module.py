import pyttsx3
import speech_recognition as sr
from transformers import BertTokenizer, BertForQuestionAnswering
import torch

class NLPModule:
    def __init__(self):
        print("Initializing NLP Module...")
        self.tokenizer = BertTokenizer.from_pretrained('bert-large-uncased-whole-word-masking-finetuned-squad')
        self.model = BertForQuestionAnswering.from_pretrained('bert-large-uncased-whole-word-masking-finetuned-squad')
        self.tts_engine = pyttsx3.init()  # Initialize the TTS engine
        self.recognizer = sr.Recognizer()  # Initialize the recognizer
        print("NLP Module initialized.")

    def answer_question(self, question, context):
        print("Answering question...")
        inputs = self.tokenizer(question, context, return_tensors='pt')
        with torch.no_grad():
            outputs = self.model(**inputs)
            answer_start = torch.argmax(outputs.start_logits)
            answer_end = torch.argmax(outputs.end_logits) + 1
            answer = self.tokenizer.convert_tokens_to_string(self.tokenizer.convert_ids_to_tokens(inputs.input_ids[0][answer_start:answer_end]))
        print("Question answered.")
        return answer

    def speak(self, text):
        """Convert the text to speech."""
        self.tts_engine.say(text)
        self.tts_engine.runAndWait()

    def listen(self):
        """Listen for a question from the user and return it as text."""
        with sr.Microphone() as source:
            print("Listening...")
            audio = self.recognizer.listen(source)
            try:
                question = self.recognizer.recognize_google(audio)
                print(f"You asked: {question}")
                return question
            except sr.UnknownValueError:
                print("Sorry, I could not understand the audio.")
                return None
            except sr.RequestError as e:
                print(f"Could not request results from Google Speech Recognition service; {e}")
                return None

# To test the module directly
if __name__ == "__main__":
    nlp = NLPModule()
    print("NLP Module is ready.")

    # Define the context for answering questions
    context = "The capital of France is Paris."

    # Listen for a question
    question = nlp.listen()
    if question:
        answer = nlp.answer_question(question, context)
        print(f"Question: {question}\nAnswer: {answer}")

        # Make the assistant speak the answer
        nlp.speak(answer)
