import os
import time
import pygame
import sounddevice as sd
from scipy.io.wavfile import write
from dotenv import load_dotenv
from groq import Groq
from faster_whisper import WhisperModel
from gtts import gTTS

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

client = Groq(api_key=api_key)
model = WhisperModel("base", device="cpu")

def record_audio():
    fs = 16000
    duration = 5
    print("Speaking...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    write("input.wav", fs, recording)

def speech_to_text():
    segments, _ = model.transcribe("input.wav", language="ar")
    text = ""
    for s in segments:
        text += s.text
    return text.strip()

def ask_ai(q):
    res = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": q}]
    )
    return res.choices[0].message.content

def speak(text):
    filename = f"answer_{int(time.time())}.mp3"
    tts = gTTS(text=text, lang="ar")
    tts.save(filename)

    pygame.mixer.init()
    pygame.mixer.music.load(filename)
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        time.sleep(0.3)

    pygame.mixer.quit()

    try:
        os.remove(filename)
    except OSError:
        pass