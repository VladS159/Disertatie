import wave
from piper import PiperVoice

# 1. Load the model
model_path = "031_dataset/model_031_8500.onnx"
voice = PiperVoice.load(model_path)

# 2. Define text
text = "Dimineața, când soarele răsare peste vârfurile munților, ceața densă începe să se risipească încet."
# text = "Propozițiile în română sunt unități de comunicare care exprimă o idee, o acțiune sau o stare, putând fi simple sau complexe."
output_path = "031_dataset/resulting_audios/audio_05_1_06.wav"

# 3. Create the WAV file
with wave.open(output_path, "wb") as wav_file:
    # Configure the WAV headers to match the 16-bit data we will receive
    wav_file.setnchannels(1)                        # Mono
    wav_file.setsampwidth(2)                        # 16-bit (2 bytes per sample)
    wav_file.setframerate(voice.config.sample_rate) # e.g. 22050 Hz

    print("Synthesizing...")

    # 4. Generate audio and write the correct bytes property
    for chunk in voice.synthesize(text):
        # We now know the correct attribute is 'audio_int16_bytes'
        wav_file.writeframes(chunk.audio_int16_bytes)

print(f"Success! Audio saved to {output_path}")