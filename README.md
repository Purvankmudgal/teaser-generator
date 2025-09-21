# Teaser Generator

Automatically creates cinematic teasers from YouTube videos. Uses Whisper for transcription and FFmpeg for cutting and merging clips. Saves a teaser video and transcript.

## Requirements
- Python 3.8+
- FFmpeg
- yt-dlp
- PyTorch
- whisper
- pydub
- scikit-learn

Install dependencies:

```bash
pip install -r requirements.txt

Usage:
python teaser_generator.py --url <YOUTUBE_VIDEO_URL> --work-dir output --target-duration 150 --whisper-model tiny
