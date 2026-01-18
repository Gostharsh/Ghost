import pyttsx3
import speech_recognition as sr

class SpeechModule:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.recognizer = sr.Recognizer()
        print("Initializing Speech Module...")
        print("Speech Module initialized.")

    def speak(self, text):
        try:
            if self.engine._inLoop:
                self.engine.endLoop()  # Stop the running loop if already active
            self.engine.say(text)
            self.engine.runAndWait()
        except RuntimeError:
            print("Error: Speech engine was already running and has been reset.")

    def listen(self):
        with sr.Microphone() as source:
            print("Listening for audio...")
            self.recognizer.adjust_for_ambient_noise(source)
            audio = self.recognizer.listen(source)
            try:
                print("Recognizing...")
                query = self.recognizer.recognize_google(audio)
                print(f"You said: {query}")
                return query
            except sr.UnknownValueError:
                print("Sorry, I didn't catch that.")
                return None
            except sr.RequestError as e:
                print(f"Could not request results from Google Speech Recognition service; {e}")
                return None

if __name__ == "__main__":
    speech = SpeechModule()
    speech.speak("This is a test of the speech module.")
    user_input = speech.listen()
