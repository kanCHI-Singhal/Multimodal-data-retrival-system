import subprocess
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

def transcribe_audio() -> str:
    """
    Transcribes an audio file using predefined server and parameters.
    
    Returns:
        str: The transcription result as a string.
    
    Raises:
        RuntimeError: If the subprocess call fails.
    """
    # Predefined parameters
    server = "grpc.nvcf.nvidia.com:443"
    use_ssl = True
    function_id = "d8dd4e9b-fbf5-4fb0-9dba-8cf436c8d965"
    authorization_token = f"Bearer {os.getenv('API_KEY')}"
    language_code = "en-US"
    input_file = "output.wav"  

    # Build the command
    command = [
        "python", "python-clients/scripts/asr/transcribe_file.py",
        "--server", server,
    ]

    if use_ssl:
        command.append("--use-ssl")

    command.extend([
        "--metadata", "function-id", function_id,
        "--metadata", "authorization", authorization_token,
        "--language-code", language_code,
        "--input-file", input_file
    ])

    # Execute the command
    try:
        result = subprocess.run(command, check=True, text=True, capture_output=True)
        return result.stdout 
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"An error occurred: {e.stderr}")