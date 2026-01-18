import os
import time
import requests
import webbrowser
import threading
import datetime
import json
import re
from nlp_module import NLPModule
import pyttsx3
import speech_recognition as sr
from vision_module import ghost_vision
from textblob import TextBlob  

# Initialize Speech Module
class SpeechModule:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.set_female_voice()

    def set_female_voice(self):
        voices = self.engine.getProperty('voices')
        for voice in voices:
            if "female" in voice.name.lower():
                self.engine.setProperty('voice', voice.id)
                break

    def speak(self, message):
        self.engine.say(message)
        self.engine.runAndWait()

    def listen(self):
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source)
            try:
                print("Listening...")
                audio = self.recognizer.listen(source)
                return self.recognizer.recognize_google(audio)
            except sr.UnknownValueError:
                return ""
            except sr.RequestError:
                return ""

speech = SpeechModule()
speech_lock = threading.Lock()

# Function to safely speak with thread lock
def safe_speak(message):
    with speech_lock:
        speech.speak(message)

# Load Knowledge Base
knowledge_file = "knowledge_base.json"

def load_knowledge():
    if os.path.exists(knowledge_file):
        with open(knowledge_file, "r") as file:
            return json.load(file)
    return {}

def save_knowledge(knowledge):
    with open(knowledge_file, "w") as file:
        json.dump(knowledge, file, indent=4)

knowledge_base = load_knowledge()

# Learn New Tasks
def learn_new_task(user_input):
    if "from now on" in user_input:
        task = user_input.replace("from now on", "").strip()
        knowledge_base["tasks"] = knowledge_base.get("tasks", []) + [task]
        save_knowledge(knowledge_base)
        safe_speak(f"I have learned to {task} automatically next time.")

# Execute Learned Tasks
def execute_learned_tasks():
    tasks = knowledge_base.get("tasks", [])
    if tasks:
        for task in tasks:
            safe_speak(f"Executing learned task: {task}")
            if "search for" in task:
                query = task.replace("search for", "").strip()
                web_search(query)
            elif "open" in task:
                open_application(task.replace("open", "").strip())
            elif "check the time" in task:
                current_time = datetime.datetime.now().strftime("%I:%M %p")
                safe_speak(f"The current time is {current_time}.")

# Function to search the web
def web_search(query):
    search_url = "https://www.google.com/search?q=" + query.replace(" ", "+")
    webbrowser.open(search_url)
    safe_speak("I found some information for you on Google.")

# Function to open applications
def open_application(app_name):
    app_paths = {
        "notepad": "C:\\Windows\\System32\\notepad.exe",
        "calculator": "C:\\Windows\\System32\\calc.exe",
        "command prompt": "C:\\Windows\\System32\\cmd.exe",
        "chrome": "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe"
    }
    app_name = app_name.lower()
    if app_name in app_paths:
        safe_speak(f"Opening {app_name}.")
        try:
            os.startfile(app_paths[app_name])
        except FileNotFoundError:
            safe_speak(f"Sorry, I couldn't find the {app_name} application.")
    else:
        safe_speak(f"Sorry, I don't know how to open {app_name}.")

# Main Execution Loop
if __name__ == "__main__":
    print("Ghost AI Assistant Started...")
    execute_learned_tasks()  # Execute learned tasks on startup
    
WAKE_WORD = "ghost"

while True:
    print("Waiting for wake word...")
    user_input = speech.listen().lower()
    
    if WAKE_WORD in user_input:
        safe_speak("Yes, I'm listening.")
        print("Wake word detected.")

        command = speech.listen().lower()
        print(f"Command received: {command}")

        learn_new_task(command)

        if "exit" in command:
            safe_speak("Goodbye!")
            break
        elif "search for" in command:
            query = command.replace("search for", "").strip()
            safe_speak(f"Searching for {query}...")
            web_search(query)
        elif "open" in command:
            open_application(command.replace("open", "").strip())
        elif "check the time" in command:
            current_time = datetime.datetime.now().strftime("%I:%M %p")
            safe_speak(f"The current time is {current_time}.")
        elif "open youtube" in command:
            safe_speak("Opening YouTube...")
            webbrowser.open("https://www.youtube.com")
        elif "remind me" in command:
            safe_speak("What should I remind you about?")
            reminder = speech.listen()
            safe_speak("When should I remind you?")
            reminder_time = speech.listen()
            try:
                reminder_thread = threading.Timer(
                    int(reminder_time) * 60,
                    safe_speak,
                    args=[f"Reminder: {reminder}"]
                )
                reminder_thread.start()
                safe_speak(f"I'll remind you about {reminder} in {reminder_time} minutes.")
            except Exception:
                safe_speak("I couldn't set the reminder. Please try again.")
        elif "shutdown computer" in command:
            safe_speak("Are you sure you want to shut down the computer? Please say yes or no.")
            confirmation = speech.listen()
            if "yes" in confirmation.lower():
                safe_speak("Shutting down the computer. Goodbye!")
                os.system("shutdown /s /t 1")
            else:
                safe_speak("Shutdown canceled.")
        else:
            safe_speak("I'm still learning. Please try asking something else.")
