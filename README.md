# File Sorter Agent

Recursively scan a folder and organize files into:

- **Image** → Men / Women (CLIP), then **With_Face** if a face is detected (OpenCV), then **year** (EXIF or file date)
- **Video** → by **year** only (no analysis)
- **Audio** → by **year**
- **Others** → everything else

Example: `Image/Women/With_Face/2024/`, `Image/Men/2023/`, `Video/2024/`, `Audio/2023/`, `Others/`.

## Quick start

```bash
# 1. Clone
git clone <your-repo-url>
cd file-sorter-agent

# 2. Install (use a venv recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Run the web interface
python app.py
```

Then open **http://localhost:5000** in your browser: choose a folder path, click **Organize**, and watch the progress.

**CLI (no web):**
```bash
python agent.py /path/to/your/folder
```

## Usage

```bash
# Organize files in a directory (recursive)
python agent.py /path/to/photos

# Preview only (no files moved)
python agent.py /path/to/photos --dry-run
```

## Requirements

- **Python** 3.8+
- **ffmpeg** (optional, for video support) – install via your system package manager
- **GPU** optional; uses CPU if no CUDA

## Notes

- For CUDA/GPU, install PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first, then: `pip install -r requirements.txt`.
