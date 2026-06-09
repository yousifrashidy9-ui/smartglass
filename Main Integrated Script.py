import os
import time
import cv2
import pygame
import sounddevice as sd
from scipy.io.wavfile import write
from dotenv import load_dotenv
from groq import Groq
from faster_whisper import WhisperModel
from ultralytics import YOLO
from gtts import gTTS

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

client = Groq(api_key=api_key)

whisper_model = WhisperModel("base", device="cpu")
yolo_model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

def speak(text):
    filename = f"temp_{int(time.time())}.mp3"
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

def record_audio():
    fs = 16000
    duration = 5
    print("🎙️ Speak now (Arabic supported)...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    write("input.wav", fs, recording)
    print("💾 Recording saved.")

def speech_to_text():
    try:
        segments, _ = whisper_model.transcribe("input.wav", language="ar")
        text = "".join([s.text for s in segments])
        return text.strip()
    except Exception as e:
        print(f" Error: {e}")
        return ""

def get_scene():
    ret, frame = cap.read()
    if not ret:
        return "Camera stream is currently unavailable."

    frame_width = frame.shape[1]
    results = yolo_model(frame)
    objects = []

    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        cls = int(box.cls[0])
        label = results[0].names[cls]
        x_center = (x1 + x2) / 2

        if x_center < frame_width / 3:
            direction = "يسار"
        elif x_center < 2 * frame_width / 3:
            direction = "أمام"
        else:
            direction = "يمين"

        objects.append(f"{label} على {direction}")

    return ", ".join(set(objects))

def ask_ai(prompt):
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error connecting to server: {e}"

print("🚀 System started successfully.")
while True:
    input("\n⏎ Press Enter to start speaking...")
    record_audio()
    command = speech_to_text()
    print("\n🗣️ You said:", command)

    if command == "":
        print("⚠️ No speech detected, please try again.")
        continue

    if any(keyword in command for keyword in ["أمام", "صف", "شايف", "طريق", "عائق"]):
        scene = get_scene()
        print(f"📷 Camera detected: {scene}")
        prompt = (
            f"You are an operating system for AI smart glasses assisting a visually impaired user. "
            f"The currently detected objects are: [{scene}]. "
            f"The user asks in Arabic: '{command}'. "
            f"Respond with a very concise, natural, and helpful Arabic answer guiding them on what to do or warning them of immediate obstacles."
        )
    else:
        prompt = (
            f"You are an operating system for AI smart glasses assisting a visually impaired user. "
            f"Answer the user's query concisely and warmly in Arabic: '{command}'"
        )

    ai_response = ask_ai(prompt)
    print(" Smart Glass response:", ai_response)
    speak(ai_response)