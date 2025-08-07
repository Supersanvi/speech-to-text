import threading
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import sounddevice as sd
import soundfile as sf
import speech_recognition as sr

stop_event = threading.Event()
audio_frames = []  # Will hold recorded audio chunks

def wait_for_enter():
    input("\nPress Enter to stop recording...\n")
    stop_event.set()

def spinner():
    spinner_chars = '|/-\\'
    idx = 0
    while not stop_event.is_set():
        sys.stdout.write('\rRecording... ' + spinner_chars[idx % len(spinner_chars)])
        sys.stdout.flush()
        idx += 1
        time.sleep(0.1)
    sys.stdout.write('\rRecording stopped.\n')

def record_until_enter(rate=16000):
    global audio_frames
    duration = 3600  # 1 hour max (won’t be reached due to Enter key)

    def callback(indata, frames, time_info, status):
        if stop_event.is_set():
            raise sd.CallbackStop()
        audio_frames.append(indata.copy())

    print("Start speaking... Press Enter to stop.")
    input_thread = threading.Thread(target=wait_for_enter)
    spinner_thread = threading.Thread(target=spinner)
    input_thread.start()
    spinner_thread.start()

    with sd.InputStream(samplerate=rate, channels=1, callback=callback):
        while not stop_event.is_set():
            time.sleep(0.1)

    audio_np = np.concatenate(audio_frames, axis=0)
    return audio_np.flatten(), rate

def save_audio(audio_np, rate, filename="audio.wav"):
    sf.write(filename, audio_np, rate)
    print(f"Audio saved as '{filename}'")

def transcribe_audio(filename="audio.wav", txtfile="transcription.txt"):
    recognizer = sr.Recognizer()
    with sr.AudioFile(filename) as source:
        audio = recognizer.record(source)
    try:
        text = recognizer.recognize_google(audio)
        print("Transcription:\n", text)
        with open(txtfile, 'w') as f:
            f.write(text)
    except sr.UnknownValueError:
        print("Could not understand the audio.")
    except sr.RequestError as e:
        print(f"Google Speech Recognition error: {e}")

def show_waveform(audio_np, rate):
    time_axis = np.linspace(0, len(audio_np) / rate, num=len(audio_np))
    plt.figure(figsize=(10, 4))
    plt.plot(time_axis, audio_np)
    plt.title("Audio Waveform")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def main():
    audio_np, rate = record_until_enter()
    save_audio(audio_np, rate)
    transcribe_audio()
    show_waveform(audio_np, rate)

if __name__ == "__main__":
    main()
    