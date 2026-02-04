import sounddevice as sd
from scipy.io.wavfile import write

def record_audio(filename: str, duration: int = 3, samplerate: int = 44100, channels: int = 1):
    """
    Records audio from the microphone and saves it to a file.

    Parameters:
        filename (str): The name of the output audio file (e.g., 'output.wav').
        duration (int): Duration of the recording in seconds. Default is 3 seconds.
        samplerate (int): Sampling rate in Hz. Default is 44100 Hz.
        channels (int): Number of audio channels. Default is 1 (mono).
    """
    print(f"Recording for {duration} seconds with {channels} channel(s) at {samplerate} Hz...")
    
    # Record audio
    audio = sd.rec(int(samplerate * duration), samplerate=samplerate, channels=channels, dtype='int16')
    sd.wait()  # Wait until recording is finished
    
    print("Recording complete. Saving file...")
    # Save as WAV file
    write(filename, samplerate, audio)
    print(f"Audio saved to {filename}")
