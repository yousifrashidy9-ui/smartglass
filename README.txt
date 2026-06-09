Smart Glass for the Visually Impaired

Smart Glass system for assisting visually impaired and blind individuals using Artificial Intelligence and Computer Vision.

Key Features

Real-time Object Detection: Uses YOLOv8 to identify objects and obstacles in front of the user.

Spatial Directional Tracking: Maps coordinates of detected objects into three zones (left, center, right) to provide precise guidance.

Natural Voice Interface: Converts user speech into text using the highly accurate Faster-Whisper model.

High-Speed LLM Brain: Leverages Llama 3.3 via Groq API to construct instant guidance instructions and handle natural conversation.

Speech Synthesis Feedback: Reads out final instructions using gTTS for clear audio feedback.

Repository Structure

smartglass.py: Main script connecting the camera, microphone, audio output, and the LLM brain.

index.html: Interactive landing page (GUI) explaining the project for GitHub Pages.

requirements.txt: List of python libraries needed to run the project.

.gitignore: Excludes temporary audio files and the heavy YOLO weights model.

Setup and Run

1. Prerequisites

Ensure you have Python 3.8+ installed on your system.

2. Clone the Repository and Install Dependencies

Open your terminal or command prompt and run:

git clone [https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME.git)
cd YOUR_REPO_NAME
pip install -r requirements.txt



3. Set Up API Key (Groq)

To keep your credentials secure, the code reads the key from a local environment file.
Create a file named .env in the root directory of the project and add your Groq API key:

GROQ_API_KEY=your_actual_api_key_here



4. Run the System

Execute the main script:

python smartglass.py



Press Enter to start speaking, and ask the glasses your question.

Core System Pipeline Scenario

User triggers the speech recording.

User speaks: "Is there any obstacle in front of me?"

The system captures a frame from the camera and processes it with YOLOv8.

The camera detects a "chair on the left" and a "bottle in the front".

Groq LLM generates an intelligent response: "Yes, there is a bottle directly in front of you and a chair on your left. Please be careful and move slightly to the right."

The user hears the voice output immediately through the smart glass speaker.