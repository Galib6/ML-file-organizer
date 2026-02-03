# File Sorter Agent - Complete Documentation

Intelligent file organization tool that automatically categorizes images, videos, audio files, and documents using AI. Organizes photos by gender (men/women), face presence, person identity, and year.

## Features

- 🎯 **Smart Image Classification**: Uses OpenAI CLIP to categorize images by gender (Men/Women)
- 👤 **Face Detection**: Identifies images with faces using OpenCV
- 🤖 **Person Recognition**: Groups photos of the same person together (optional)
- 📅 **Date Organization**: Extracts EXIF data or uses file modification dates
- 🎬 **Multi-Format Support**: Images, videos, audio files, and other documents
- 🌐 **Web Interface**: Easy-to-use browser-based UI with folder browser
- 💻 **CLI Support**: Command-line interface for batch processing
- 🚀 **GPU Acceleration**: CUDA support for faster processing

## Folder Structure Output

```
YourFolder/
├── Image/
│   ├── Men/
│   │   ├── Person_001/        # Same person grouped (if enabled)
│   │   │   ├── 2024/
│   │   │   └── 2025/
│   │   ├── Person_002/
│   │   │   └── 2024/
│   │   ├── With_Face/         # Faces detected but not grouped
│   │   │   └── 2024/
│   │   └── 2024/              # No face detected
│   ├── Women/
│   │   ├── Person_001/
│   │   │   └── 2024/
│   │   ├── With_Face/
│   │   │   └── 2024/
│   │   └── 2024/
│   └── Uncategorized/
│       └── 2024/
├── Video/
│   ├── 2024/
│   └── 2025/
├── Audio/
│   └── 2024/
└── Others/
```

## Installation

### Prerequisites

**Linux (Ubuntu/Debian):**
```bash
sudo apt update
sudo apt install cmake build-essential python3-dev libopenblas-dev liblapack-dev
```

**Windows:**
- Install Python 3.8+ from https://python.org
- Install CMake from https://cmake.org/download/
- Install Visual Studio Build Tools (Desktop development with C++)

### Setup

1. **Clone or download the project:**
```bash
cd ~/Documents
# (or extract the zip file here)
```

2. **Create virtual environment:**
```bash
cd file-sorter-agent
python3 -m venv activate  # Linux/Mac
python -m venv activate   # Windows
```

3. **Activate virtual environment:**
```bash
source activate/bin/activate  # Linux/Mac
activate\Scripts\activate     # Windows
```

4. **Install dependencies:**
```bash
pip install -r requirements.txt
```

**Note:** If `face-recognition` fails to install, the app will still work without person grouping feature.

## Usage

### Web Interface (Recommended)

1. **Start the server:**
```bash
python app.py
```

2. **Open browser:**
Navigate to `http://localhost:5000`

3. **Use the interface:**
   - Click **Browse** to select a folder
   - Navigate through directories by clicking folder names
   - Double-click to select, or click "✓ Select this folder"
   - Check **"Group photos by same person"** to enable face recognition
   - Click **Organize** to start processing
   - View real-time progress and results

### Command Line Interface

**Basic usage:**
```bash
python agent.py /path/to/your/folder
```

**Dry run (preview without moving files):**
```bash
python agent.py /path/to/your/folder --dry-run
```

**Enable person grouping:**
```bash
python agent.py /path/to/your/folder --group-by-person
```

**Combined options:**
```bash
python agent.py /path/to/your/folder --group-by-person --dry-run
```

## Configuration

### Adjust Classification Thresholds

Edit `agent.py` to customize behavior:

```python
# Gender classification margin (default 0.15 = 15%)
margin = 0.15  # Increase for stricter classification

# Minimum confidence (default 0.1)
if total_score < 0.1:  # Increase to require higher confidence

# Face detection - Multiple passes with different parameters
detection_params = [
    {'scaleFactor': 1.05, 'minNeighbors': 3, 'minSize': (30, 30)},  # Sensitive
    {'scaleFactor': 1.1, 'minNeighbors': 5, 'minSize': (40, 40)},   # Balanced
    {'scaleFactor': 1.2, 'minNeighbors': 4, 'minSize': (25, 25)},   # Wide range
]

# Face recognition - Improved accuracy settings
FACE_DISTANCE_THRESHOLD = 0.5       # Main threshold (lower = stricter)
FACE_DISTANCE_STRICT = 0.45         # Strict threshold for high confidence
MIN_FACE_SIZE = 30                  # Minimum face size in pixels
MULTIPLE_ENCODINGS_PER_FACE = 3     # Store multiple samples per person
```

### Face Recognition Quality Features

The improved face recognition system includes:

1. **CNN-based face detection** - More accurate than HOG (default)
2. **Multi-pass face detection** - Three detection attempts with different parameters
3. **Face quality filtering** - Rejects faces smaller than 30x30 pixels
4. **Multiple encodings per person** - Stores up to 3 samples per person for better matching
5. **Distance-based matching** - Uses average of top 3 closest matches
6. **Dual threshold system**:
   - Strict threshold (0.45) for high confidence matches
   - Relaxed threshold (0.5) with 50% voting requirement
7. **Encoding rotation** - Keeps fresh samples by replacing oldest encodings

# Line ~59: Minimum photos for person folder (default 2)
MIN_FACES_FOR_PERSON_FOLDER = 2  # Increase to require more photos
```

### Supported File Formats

**Images:**
`.jpg`, `.jpeg`, `.png`, `.webp`, `.gif`, `.bmp`, `.heic`, `.heif`

**Videos:**
`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`, `.m4v`

**Audio:**
`.mp3`, `.wav`, `.m4a`, `.flac`, `.aac`, `.ogg`, `.wma`, `.opus`

## How It Works

1. **Scanning**: Recursively finds all files in the target directory
2. **Image Analysis**: 
   - Uses OpenAI CLIP model to classify gender
   - OpenCV Haar Cascade for face detection
   - Face-recognition library for person identification (optional)
3. **Date Extraction**: Reads EXIF data (images) or file modification time
4. **Organization**: Moves files to categorized folders
5. **Progress**: Real-time updates via web UI or terminal

## Troubleshooting

### Face Recognition Not Working

**Symptoms:** Warning message: `face_recognition not installed`

**Solution:**
```bash
# Linux
sudo apt install cmake build-essential python3-dev libopenblas-dev liblapack-dev
source activate/bin/activate
pip install dlib face-recognition

# Windows
pip install dlib-binary face-recognition
```

**Alternative:** The app works fine without it - only person grouping is disabled.

### CUDA/GPU Issues

**Symptoms:** Slow processing or CUDA errors

**Solution:**
```bash
# Force CPU mode
export CUDA_VISIBLE_DEVICES=""
python app.py
```

Or edit `agent.py` line 23:
```python
DEVICE = "cpu"  # Force CPU usage
```

### Port Already in Use

**Symptoms:** `Address already in use`

**Solution:**
```bash
# Find and kill process using port 5000
lsof -ti:5000 | xargs kill -9  # Linux/Mac
netstat -ano | findstr :5000   # Windows (then kill PID)
```

Or change port in `app.py`:
```python
app.run(host="0.0.0.0", port=5001)  # Use different port
```

### Permission Errors

**Symptoms:** Cannot move files

**Solution:**
- Check folder permissions
- Run with appropriate user privileges
- Ensure target folder is not read-only

### Memory Issues

**Symptoms:** Out of memory errors

**Solution:**
- Process smaller batches of files
- Use CPU instead of GPU
- Disable person grouping feature

## Performance Tips

1. **Use GPU**: Install PyTorch with CUDA for 5-10x faster processing
2. **Dry Run First**: Test with `--dry-run` before actual organization
3. **Batch Processing**: Process folders in smaller chunks if needed
4. **Skip Person Grouping**: Disable if not needed (much faster)
5. **Close Other Apps**: Free up RAM for better performance

## API Reference

### Web API Endpoints

**Start Organization:**
```http
POST /api/organize
Content-Type: application/json

{
  "path": "/path/to/folder",
  "groupByPerson": false
}
```

**Response:**
```json
{
  "ok": true,
  "message": "Started"
}
```

**Check Status:**
```http
GET /api/status
```

**Response:**
```json
{
  "running": true,
  "current": 50,
  "total": 100,
  "message": "Organizing...",
  "file": "photo.jpg",
  "result": {
    "moved": 45,
    "skipped": 2,
    "errors": 3,
    "persons_found": 5,
    "by_category": {
      "Image": 40,
      "Video": 5
    }
  }
}
```

**Browse Folders:**
```http
GET /api/browse_folder?path=/home/user
```

**Response:**
```json
{
  "ok": true,
  "current": "/home/user",
  "dirs": [
    {
      "name": "Photos",
      "path": "/home/user/Photos"
    },
    {
      "name": "Downloads",
      "path": "/home/user/Downloads"
    }
  ]
}
```

## Python API

### organize_directory()

```python
from agent import organize_directory

stats = organize_directory(
    target_dir="/path/to/folder",
    dry_run=False,
    group_by_person=False,
    progress_callback=None
)

print(f"Moved: {stats['moved']}")
print(f"Persons found: {stats['persons_found']}")
```

**Parameters:**
- `target_dir` (str): Path to directory to organize
- `dry_run` (bool): If True, don't move files (default: False)
- `group_by_person` (bool): Enable person grouping (default: False)
- `progress_callback` (callable): Function(current, total, filename) for progress updates

**Returns:**
```python
{
    "moved": 100,
    "skipped": 5,
    "errors": 2,
    "persons_found": 8,
    "by_category": {
        "Image": 80,
        "Video": 15,
        "Audio": 3,
        "Others": 2
    }
}
```

## Technical Stack

- **AI/ML**: OpenAI CLIP (ViT-B/32), face-recognition, dlib
- **Computer Vision**: OpenCV (Haar Cascade face detection)
- **Web Framework**: Flask
- **Deep Learning**: PyTorch
- **Image Processing**: Pillow (PIL)
- **UI**: Vanilla JavaScript, HTML5, CSS3

## System Requirements

**Minimum:**
- Python 3.8+
- 4GB RAM
- 2GB free disk space
- CPU: Dual-core 2GHz+

**Recommended:**
- Python 3.10+
- 8GB+ RAM
- NVIDIA GPU with CUDA support
- SSD storage
- CPU: Quad-core 3GHz+

## Architecture

```
file-sorter-agent/
├── agent.py              # Core logic & CLI
├── app.py                # Flask web server
├── requirements.txt      # Python dependencies
├── static/
│   └── index.html       # Web interface
└── activate/             # Virtual environment
```

### Key Components

1. **CLIP Model** (`agent.py:get_model()`): Gender classification using vision-language model
2. **Face Detection** (`agent.py:face_detected()`): OpenCV Haar Cascade classifier
3. **Face Recognition** (`agent.py:group_faces_by_person()`): Deep learning face embeddings
4. **File Scanner** (`agent.py:collect_files_recursively()`): Recursive directory traversal
5. **Organizer** (`agent.py:organize_directory()`): Main orchestration logic

## Security Considerations

- **File Permissions**: Runs with user's file system permissions
- **Path Validation**: Validates directory paths before processing
- **No External Uploads**: All processing is local
- **API Security**: Web server runs on localhost by default
- **Dry Run Mode**: Test before making changes

## Limitations

1. **Gender Binary**: Only classifies as Men/Women (can be extended)
2. **Single Face**: Person grouping uses first detected face per image
3. **CLIP Accuracy**: ~85-90% accurate for gender classification
4. **Face Detection**: May miss faces in low light or unusual angles
5. **Memory**: Large photo collections require significant RAM
6. **Speed**: Person grouping can be slow for 1000+ images

## Future Enhancements

- [ ] Age group classification
- [ ] Object/scene detection
- [ ] Duplicate detection
- [ ] Image quality assessment
- [ ] Batch rename functionality
- [ ] Cloud storage integration
- [ ] Mobile app support
- [ ] Multi-language support

## FAQ

**Q: Does it modify original files?**
A: No, it only moves files to organized folders. Use `--dry-run` to preview first.

**Q: What if classification is wrong?**
A: You can manually move files. Adjust thresholds in `agent.py` for better accuracy.

**Q: Can I undo organization?**
A: No automatic undo, but files are just moved, not deleted. You can manually reorganize.

**Q: Does it work offline?**
A: Yes, all processing is local. Models are downloaded once during first use.

**Q: How long does it take?**
A: ~1-2 seconds per image without person grouping, ~5-10 seconds with grouping.

**Q: Can I run multiple instances?**
A: Yes, but don't organize the same folder simultaneously.

## Contributing

Contributions welcome! Areas for improvement:
- Better classification models
- Additional file type support
- Performance optimizations
- UI enhancements
- Documentation improvements

## License

This project is open source and available for personal and commercial use.

## Credits

- OpenAI CLIP model for image-text understanding
- face_recognition library by Adam Geitgey
- OpenCV for computer vision capabilities
- PyTorch for deep learning framework
- Flask for web framework

## Support

For issues, questions, or suggestions:
1. Check this documentation
2. Review the code comments in `agent.py` and `app.py`
3. Test with `--dry-run` flag first
4. Check system requirements and dependencies

## Version History

**v1.0.0** (February 2026)
- Initial release
- Gender classification with CLIP
- Face detection with OpenCV
- Person grouping with face-recognition
- Web interface with folder browser
- CLI support with dry-run mode
- Multi-format file support
- Real-time progress tracking
- EXIF date extraction
- GPU acceleration support
