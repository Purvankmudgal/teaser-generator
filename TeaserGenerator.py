#!/usr/bin/env python3

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import List

import torch
import whisper
from pydub import AudioSegment

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

@dataclass
class Segment:
    start: float
    end: float
    text: str

def run(cmd: list):
    print("+", " ".join(shlex.quote(x) for x in cmd))
    subprocess.run(cmd, check=True)

def ensure_tool(name: str):
    if shutil.which(name) is None:
        print(f"ERROR: Required tool '{name}' not found in PATH. Please install it.")
        sys.exit(1)

def download_video(url: str, out_dir: str) -> str:
    ensure_tool("yt-dlp")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "input.%(ext)s")
    run([
        "yt-dlp",
        "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/mp4",
        "--merge-output-format", "mp4",
        url, "-o", out_path
    ])
    for fname in os.listdir(out_dir):
        if fname.startswith("input.") and fname.endswith(".mp4"):
            return os.path.join(out_dir, fname)
    raise FileNotFoundError("Downloaded mp4 not found")

def extract_audio(video_path: str, out_audio: str) -> str:
    ensure_tool("ffmpeg")
    run(["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", out_audio])
    return out_audio

def transcribe_with_whisper(audio_path: str, model_name: str = "tiny", output_dir: str = ".") -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(model_name, device=device)
    print(f"Transcribing with Whisper model={model_name} on {device}...")

    audio = AudioSegment.from_wav(audio_path)
    chunk_ms = 10 * 60 * 1000
    chunks = [audio[i:i + chunk_ms] for i in range(0, len(audio), chunk_ms)]

    all_segments = []
    full_text = ""
    for i, chunk in enumerate(chunks):
        chunk_file = os.path.join(output_dir, f"chunk_{i}.wav")
        chunk.export(chunk_file, format="wav")
        result = model.transcribe(chunk_file, verbose=False)
        for seg in result.get("segments", []):
            start = seg["start"] + (i * chunk_ms / 1000)
            end = seg["end"] + (i * chunk_ms / 1000)
            all_segments.append(Segment(start=start, end=end, text=seg["text"].strip()))
        full_text += " " + result.get("text", "")

    with open(os.path.join(output_dir, "transcript.json"), "w", encoding="utf-8") as f:
        json.dump({"segments": [s.__dict__ for s in all_segments], "text": full_text}, f, indent=2)

    return {"segments": [s.__dict__ for s in all_segments], "text": full_text}

def whisper_to_segments(result: dict) -> List[Segment]:
    return [Segment(start=s["start"], end=s["end"], text=s["text"]) for s in result.get("segments", [])]

def select_segments(segments: List[Segment], target_seconds: int = 150, num_clips: int = 12) -> List[Segment]:
    """
    Select important sentences using TF-IDF scoring and keep sentences intact.
    """
    if not segments:
        return []

    # Convert text to TF-IDF vectors
    texts = [s.text for s in segments]
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(texts)
    scores = np.array(tfidf_matrix.sum(axis=1)).flatten()
    
    # Weight by duration to favor longer segments with important words
    durations = np.array([s.end - s.start for s in segments])
    weighted_scores = scores * durations

    # Pick top segments
    top_indices = weighted_scores.argsort()[::-1][:num_clips]
    selected = [segments[i] for i in top_indices]

    # Sort by start time to maintain correct video flow
    selected.sort(key=lambda s: s.start)

    # Optional: trim total duration if exceeds target
    total_dur = sum(s.end - s.start for s in selected)
    if total_dur > target_seconds:
        scale = target_seconds / total_dur
        new_segments = []
        for s in selected:
            dur = max(1.0, (s.end - s.start) * scale)
            new_segments.append(Segment(s.start, s.start + dur, s.text))
        selected = new_segments

    return selected

def cut_clips(video_path: str, segments: List[Segment], out_dir: str) -> List[str]:
    ensure_tool("ffmpeg")
    os.makedirs(out_dir, exist_ok=True)
    codec = "h264_nvenc" if torch.cuda.is_available() else "libx264"

    clip_paths = []
    for i, s in enumerate(segments):
        start, dur = s.start, max(1.0, s.end - s.start)
        out_clip = os.path.join(out_dir, f"clip_{i:02d}.mp4")
        cmd = [
            "ffmpeg", "-y", "-ss", f"{start:.2f}", "-t", f"{dur:.2f}",
            "-i", video_path,
            "-c:v", codec, "-preset", "fast", "-b:v", "3M",
            "-c:a", "aac", "-b:a", "128k",
            out_clip
        ]
        run(cmd)
        clip_paths.append(out_clip)
    return clip_paths

def concatenate_clips(clip_paths: List[str], out_path: str):
    ensure_tool("ffmpeg")
    list_file = os.path.join(os.path.dirname(out_path), "clips.txt")
    with open(list_file, "w") as f:
        for p in clip_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")
    run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file,
        "-c:v", "h264_nvenc" if torch.cuda.is_available() else "libx264",
        "-c:a", "aac", out_path
    ])

def generate_teaser(url: str, work_dir: str, target_seconds: int, whisper_model: str):
    os.makedirs(work_dir, exist_ok=True)
    video = download_video(url, os.path.join(work_dir, "video"))
    audio = extract_audio(video, os.path.join(work_dir, "audio.wav"))
    whisper_out = transcribe_with_whisper(audio, model_name=whisper_model, output_dir=work_dir)
    segments = whisper_to_segments(whisper_out)
    selected = select_segments(segments, target_seconds, num_clips=12)
    if not selected:
        print("No segments found!")
        return
    clips = cut_clips(video, selected, os.path.join(work_dir, "clips"))
    out_file = os.path.join(work_dir, "teaser.mp4")
    concatenate_clips(clips, out_file)
    print("✅ Teaser created:", out_file)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True, help="YouTube video URL")
    p.add_argument("--work-dir", default="output")
    p.add_argument("--target-duration", type=int, default=150)
    p.add_argument("--whisper-model", default="tiny")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    generate_teaser(args.url, args.work_dir, args.target_duration, args.whisper_model)
