#!/usr/bin/env python3
"""
File organizer: recursively scan a directory and organize into:
  Image/Men|Women/[With_Face|]/YEAR, Video/YEAR, Audio/YEAR, Others.
Uses CLIP for men/women, OpenCV for face detection, EXIF/mtime for year.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from typing import Callable

import torch
import clip
from PIL import Image
from tqdm import tqdm
import gc

# Memory management settings
MAX_IMAGE_SIZE = 1024  # Max dimension for images (resize larger ones)
MAX_FACE_IMAGE_SIZE = 800  # Max dimension for face recognition
GC_INTERVAL = 10  # Run garbage collection every N images
MAX_GPU_MEMORY_GB = 5.0  # Target max GPU memory usage

# Optional face recognition
try:
    import face_recognition
    import numpy as np
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False
    print("Warning: face_recognition not installed. Face grouping disabled.")
    print("To enable: sudo apt install cmake build-essential && pip install face-recognition")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Top-level folders (don't recurse into these)
TOP_FOLDERS = ("Image", "Audio", "Video", "Others")
IMAGE_FOLDER = "Image"
AUDIO_FOLDER = "Audio"
VIDEO_FOLDER = "Video"
OTHERS_FOLDER = "Others"

# Inside Image: Men / Women; optional With_Face subfolder, then Year
MEN_SUB = "Men"
WOMEN_SUB = "Women"
WITH_FACE_SUB = "With_Face"
IMAGE_UNCATEGORIZED = "Uncategorized"

MEN_KEYWORDS = [
    "a photo of a man",
    "a photo of a male person",
    "a man's face",
    "male",
    "a photo of men",
    "a photo of a boy",
]
WOMEN_KEYWORDS = [
    "a photo of a woman",
    "a photo of a female person",
    "a woman's face",
    "female",
    "a photo of women",
    "a photo of a girl",
]
CLIP_KEYWORDS = MEN_KEYWORDS + WOMEN_KEYWORDS

# Face recognition settings
FACE_DISTANCE_THRESHOLD = 0.5  # Lower = stricter matching (0.5 for more accuracy)
FACE_DISTANCE_STRICT = 0.45    # Strict threshold for high confidence matches
MIN_FACES_FOR_PERSON_FOLDER = 2  # Minimum photos to create a person folder
MIN_FACE_SIZE = 30  # Minimum face size in pixels for quality
MULTIPLE_ENCODINGS_PER_FACE = 3  # Store multiple encodings per person for better matching

# Group photo settings
FACE_GROUP_MIN = 2  # Number of faces that constitutes a group photo (>=2)
GROUP_FOLDER_NAME = "Group"  # Subfolder name for group photos

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".heic", ".heif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg", ".wma", ".opus"}

_model = None
_preprocess = None
_text_tokens = None  # Cached tokenized CLIP keywords
_face_cascade = None
_cv2 = None  # Lazy-loaded cv2 module


def _get_cv2():
    """Lazy load cv2 to avoid import overhead if not needed."""
    global _cv2
    if _cv2 is None:
        import cv2
        _cv2 = cv2
    return _cv2


def get_model():
    """Load CLIP model and cache tokenized text."""
    global _model, _preprocess, _text_tokens
    if _model is None:
        # Limit GPU memory if using CUDA
        if DEVICE == "cuda":
            # Set memory fraction to limit usage
            torch.cuda.set_per_process_memory_fraction(MAX_GPU_MEMORY_GB / torch.cuda.get_device_properties(0).total_memory * (1024**3))
            torch.cuda.empty_cache()
        _model, _preprocess = clip.load("ViT-B/32", device=DEVICE)
        _text_tokens = clip.tokenize(CLIP_KEYWORDS).to(DEVICE)
    return _model, _preprocess


def clear_memory():
    """Clear GPU and CPU memory."""
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def resize_image_if_needed(image: Image.Image, max_size: int) -> Image.Image:
    """Resize image if larger than max_size to save memory."""
    w, h = image.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        return image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return image


def get_face_cascade():
    """Get or initialize the face cascade classifier."""
    global _face_cascade
    if _face_cascade is None:
        try:
            cv2 = _get_cv2()
            cascade_path = os.path.join(os.path.dirname(cv2.__file__), "data", "haarcascade_frontalface_default.xml")
            _face_cascade = cv2.CascadeClassifier(cascade_path)
        except Exception:
            _face_cascade = False  # disabled
    return _face_cascade


def get_year(path: str, is_image: bool = False) -> str:
    """Return 4-digit year from EXIF (images) or file mtime."""
    if is_image:
        try:
            with Image.open(path) as img:
                exif = img.getexif() or {}
            # 36867 = DateTimeOriginal, 306 = DateTime
            for tag_id in (36867, 306):
                val = exif.get(tag_id)
                if val:
                    # "YYYY:MM:DD HH:MM:SS"
                    return str(val)[:4] if len(str(val)) >= 4 else None
        except Exception:
            pass
    try:
        mtime = os.path.getmtime(path)
        return datetime.fromtimestamp(mtime).strftime("%Y")
    except OSError:
        return datetime.now().strftime("%Y")


# Pre-defined detection parameters (avoid recreating each call)
_DETECTION_PARAMS = (
    (1.05, 3, (30, 30)),  # Sensitive
    (1.1, 5, (40, 40)),   # Balanced  
    (1.2, 4, (25, 25)),   # Wide range
)


def detect_faces(path: str) -> int:
    """Return the number of faces detected in the image.

    Uses Haar cascade first (fast), then falls back to `face_recognition` (CNN then HOG).
    Resizes the image for face_recognition to save memory.
    """
    cascade = get_face_cascade()
    try:
        cv2 = _get_cv2()
        img = cv2.imread(path)
        if img is None:
            return 0
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Improve contrast for detection
        try:
            gray_eq = cv2.equalizeHist(gray)
        except Exception:
            gray_eq = gray

        # Try multiple detection passes with different parameters using Haar
        if cascade is not False:
            for scale, neighbors, min_size in _DETECTION_PARAMS:
                faces = cascade.detectMultiScale(
                    gray_eq,
                    scaleFactor=scale,
                    minNeighbors=neighbors,
                    minSize=min_size,
                    flags=cv2.CASCADE_SCALE_IMAGE
                )
                if len(faces) > 0:
                    return len(faces)

        # Fallback: use face_recognition for improved accuracy (CNN then HOG)
        if FACE_RECOGNITION_AVAILABLE:
            try:
                pil = Image.open(path)
                pil = resize_image_if_needed(pil, MAX_FACE_IMAGE_SIZE)
                img_rgb = np.array(pil.convert("RGB"))
                pil.close()

                # Try CNN first (more accurate), fall back to HOG if unavailable or fails
                try:
                    locations = face_recognition.face_locations(img_rgb, model='cnn')
                except Exception:
                    locations = face_recognition.face_locations(img_rgb, model='hog')

                if locations:
                    return len(locations)
            except Exception:
                pass

        return 0
    except Exception as e:
        print(f"Face detection error for {path}: {e}")
        return 0


def face_detected(path: str) -> bool:
    """Compatibility wrapper that returns True if any face is detected."""
    return detect_faces(path) > 0


def get_face_encodings(image_path: str, model: str = 'large') -> list:
    """Extract face encodings from an image with quality checks.
    
    Args:
        image_path: Path to the image file
        model: 'large' (more accurate, slower) or 'small' (faster, less accurate)
    
    Returns:
        List of face encodings (128-d vectors)
    """
    if not FACE_RECOGNITION_AVAILABLE:
        return []
    try:
        # Load and resize image to limit memory usage
        pil_image = Image.open(image_path)
        pil_image = resize_image_if_needed(pil_image, MAX_FACE_IMAGE_SIZE)
        image = np.array(pil_image)
        pil_image.close()
        del pil_image
        
        # Use HOG model (much less memory than CNN) unless really needed
        # CNN uses ~2-4GB GPU memory per image
        detection_model = 'hog'  # Use HOG to save memory (CNN is very heavy)
        face_locations = face_recognition.face_locations(image, model=detection_model)
        
        # Filter out faces that are too small (likely false positives)
        quality_faces = []
        for (top, right, bottom, left) in face_locations:
            width = right - left
            height = bottom - top
            # Adjust min size based on resize ratio
            adjusted_min = MIN_FACE_SIZE * (MAX_FACE_IMAGE_SIZE / 1000)
            if width >= adjusted_min and height >= adjusted_min:
                quality_faces.append((top, right, bottom, left))
        
        if not quality_faces:
            del image
            return []
        
        # Get encodings with the specified model
        face_encodings = face_recognition.face_encodings(
            image, 
            known_face_locations=quality_faces,
            model='small',  # Use small model to save memory
            num_jitters=1  # Reduced jitters to save memory
        )
        # Clean up to free memory
        del image
        return face_encodings
    except Exception as e:
        # print(f"Error extracting face encoding from {image_path}: {e}")
        return []


def find_matching_person_id(face_encoding, known_faces: dict) -> str | None:
    """Find if this face matches any known person using distance-based matching.
    
    Uses both strict and relaxed thresholds with voting to improve accuracy.
    
    Returns person_id or None.
    """
    if not FACE_RECOGNITION_AVAILABLE:
        return None
    
    best_match = None
    best_distance = float('inf')
    
    for person_id, encodings in known_faces.items():
        # Calculate distances to all known encodings of this person
        distances = face_recognition.face_distance(encodings, face_encoding)
        
        if len(distances) == 0:
            continue
        
        # Use average of top 3 closest matches for robustness
        top_distances = sorted(distances)[:min(3, len(distances))]
        avg_distance = sum(top_distances) / len(top_distances)
        
        # Check strict threshold first for high confidence
        if avg_distance < FACE_DISTANCE_STRICT:
            if avg_distance < best_distance:
                best_distance = avg_distance
                best_match = person_id
        # Then check relaxed threshold with voting
        elif avg_distance < FACE_DISTANCE_THRESHOLD:
            # Require at least 50% of encodings to match
            matches = face_recognition.compare_faces(encodings, face_encoding, tolerance=FACE_DISTANCE_THRESHOLD)
            match_ratio = sum(matches) / len(matches)
            if match_ratio >= 0.5 and avg_distance < best_distance:
                best_distance = avg_distance
                best_match = person_id
    
    return best_match


def group_faces_by_person(image_paths: list[str]) -> dict[str, list[str]]:
    """Group images by the people in them with improved accuracy.
    
    Uses CNN model for better face detection, multiple encodings per person,
    and distance-based matching.
    
    Returns {person_id: [image_paths]}
    """
    if not FACE_RECOGNITION_AVAILABLE:
        print("\nWarning: Face recognition not available. Skipping face grouping.")
        return {}
    
    known_faces = {}  # {person_id: [face_encodings]}
    person_images = {}  # {person_id: [image_paths]}
    unmatched_images = []
    next_person_id = 1
    
    print("\nAnalyzing faces for grouping (memory-optimized mode)...")
    for idx, img_path in enumerate(tqdm(image_paths, desc="Face grouping")):
        # Skip images that have multiple faces (group photos) or no faces
        num_faces = detect_faces(img_path)
        if num_faces == 0:
            unmatched_images.append(img_path)
            continue
        if num_faces > 1:
            # Add to a special group photos bucket
            person_images.setdefault("Group_Photos", []).append(img_path)
            continue

        # Use memory-efficient settings for single-face images
        encodings = get_face_encodings(img_path, model='small')
        
        # Periodic memory cleanup
        if idx > 0 and idx % GC_INTERVAL == 0:
            clear_memory()
        
        if not encodings:
            unmatched_images.append(img_path)
            continue
        
        # Use first/largest face in image for grouping
        face_encoding = encodings[0]
        
        # Try to match with existing persons
        person_id = find_matching_person_id(face_encoding, known_faces)
        
        if person_id is None:
            # New person found
            person_id = f"Person_{next_person_id:03d}"
            next_person_id += 1
            known_faces[person_id] = []
            person_images[person_id] = []
        
        # Store multiple encodings per person (up to limit) for better future matching
        if len(known_faces[person_id]) < MULTIPLE_ENCODINGS_PER_FACE:
            known_faces[person_id].append(face_encoding)
        else:
            # Replace oldest encoding to keep fresh samples
            known_faces[person_id].pop(0)
            known_faces[person_id].append(face_encoding)
        
        person_images[person_id].append(img_path)
    
    # Add unmatched to special category
    if unmatched_images:
        person_images["No_Face_Detected"] = unmatched_images
    
    return person_images


def analyze_image(path: str) -> dict[str, float]:
    """Return CLIP scores for men/women keywords."""
    global _text_tokens
    try:
        model, preprocess = get_model()
        with Image.open(path) as img:
            # Resize large images to reduce memory usage
            img_resized = resize_image_if_needed(img, MAX_IMAGE_SIZE)
            img_rgb = img_resized.convert("RGB")
            image = preprocess(img_rgb).unsqueeze(0).to(DEVICE)
            if img_resized is not img:
                img_resized.close()
        
        # Use cached text tokens (tokenization is expensive)
        with torch.no_grad():
            img_feat = model.encode_image(image)
            txt_feat = model.encode_text(_text_tokens)
            probs = (img_feat @ txt_feat.T).softmax(dim=-1)[0]
            result = dict(zip(CLIP_KEYWORDS, probs.tolist()))
        
        # Clean up tensors
        del image, img_feat, probs
        
        return result
    except Exception as e:
        print(f"Error analyzing image {path}: {e}")
        return {}


def classify_image(scores: dict[str, float] | None) -> str:
    """Returns Men, Women, or Uncategorized."""
    if not scores:
        return IMAGE_UNCATEGORIZED
    
    # Sum all keyword scores for each gender
    men_score = sum(scores.get(k, 0) for k in MEN_KEYWORDS)
    women_score = sum(scores.get(k, 0) for k in WOMEN_KEYWORDS)
    
    # Use a relative threshold - need clear difference
    total_score = men_score + women_score
    if total_score < 0.1:  # Too low confidence overall
        return IMAGE_UNCATEGORIZED
    
    # Need at least 15% margin to classify
    margin = 0.15
    if women_score > men_score * (1 + margin):
        return WOMEN_SUB
    elif men_score > women_score * (1 + margin):
        return MEN_SUB
    else:
        return IMAGE_UNCATEGORIZED


def extract_frames(video: str, out_dir: str, max_frames: int = 5) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    out_pattern = os.path.join(out_dir, "frame_%03d.jpg")
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-i", video,
            "-vf", "fps=0.2", "-frames:v", str(max_frames),
            out_pattern,
        ],
        capture_output=True,
        timeout=60,
    )
    if result.returncode != 0:
        return []
    return [os.path.join(out_dir, f) for f in sorted(os.listdir(out_dir)) if f.endswith(".jpg")]


def analyze_video(video: str) -> dict | None:
    import tempfile
    with tempfile.TemporaryDirectory(prefix="clip_frames_") as tmp:
        frames = extract_frames(video, tmp, max_frames=5)
        if not frames:
            return None
        scores = {}
        for path in frames[:5]:
            try:
                s = analyze_image(path)
                for k, v in s.items():
                    scores[k] = scores.get(k, 0) + v
            except Exception:
                continue
        if not scores:
            return None
        return scores


def move_file(src: str, dest_dir: str) -> bool:
    try:
        os.makedirs(dest_dir, exist_ok=True)
        dest_path = os.path.join(dest_dir, os.path.basename(src))
        if os.path.abspath(src) == os.path.abspath(dest_path):
            return True
        if os.path.exists(dest_path):
            base, ext = os.path.splitext(os.path.basename(src))
            dest_path = os.path.join(dest_dir, f"{base}_dup{ext}")
        shutil.move(src, dest_path)
        return True
    except OSError:
        return False


def collect_files_recursively(target_dir: str) -> list[str]:
    target_dir = os.path.abspath(target_dir)
    files: list[str] = []
    for root, dirs, filenames in os.walk(target_dir, topdown=True):
        dirs[:] = [d for d in dirs if d not in TOP_FOLDERS]
        for name in filenames:
            if name.startswith("."):
                continue
            files.append(os.path.join(root, name))
    return files


def _dest_image(target_dir: str, gender: str, has_face: bool, year: str, person_id: str | None = None, is_group: bool = False) -> str:
    """Destination for images organized as:
        - If no face detected: move to top-level Others
        - If face detected and is a group photo: Image/<Gender>/Group/<Year>/
        - If face detected and person known: Image/<Gender>/Grouped/<Year>/Person_XXX
        - If face detected but person unknown: Image/<Gender>/With_Face/<Year>/Unassigned
    """
    # If no face, send to top-level Others as requested
    if not has_face:
        return os.path.join(target_dir, OTHERS_FOLDER)

    # Use gender (or Uncategorized) then group folder, then year, then person/unassigned
    gender_folder = gender if gender else IMAGE_UNCATEGORIZED
    parts = [target_dir, IMAGE_FOLDER, gender_folder]

    # If group photo, place in Group folder
    if is_group:
        parts.append(GROUP_FOLDER_NAME)
        parts.append(year)
        return os.path.join(*parts)

    group_folder = "Grouped" if person_id else WITH_FACE_SUB
    parts.append(group_folder)

    parts.append(year)

    if person_id:
        parts.append(person_id)
    else:
        parts.append("Unassigned")

    return os.path.join(*parts)


def _dest_video(target_dir: str, year: str) -> str:
    return os.path.join(target_dir, VIDEO_FOLDER, year)


def _dest_audio(target_dir: str, year: str) -> str:
    return os.path.join(target_dir, AUDIO_FOLDER, year)


def organize_directory(
    target_dir: str,
    dry_run: bool = False,
    group_by_person: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict:
    """
    Organize into Image/Men|Women/[Person_XXX|With_Face|]/YEAR, Video/YEAR, Audio/YEAR, Others.
    If group_by_person=True, images with faces are grouped by person.
    progress_callback(current_index, total, current_filename) each file.
    """
    target_dir = os.path.abspath(target_dir)
    if not os.path.isdir(target_dir):
        return {"error": f"Not a directory: {target_dir}"}

    stats = {
        "moved": 0,
        "skipped": 0,
        "errors": 0,
        "by_category": {},
        "persons_found": 0,
        "group_photos": 0,
    }
    for name in TOP_FOLDERS:
        stats["by_category"][name] = 0

    # Send initial progress
    if progress_callback:
        progress_callback(0, 0, "Scanning directory...")

    files = collect_files_recursively(target_dir)
    
    if not files:
        return {"error": "No files found in directory"}
    
    # Separate images for face grouping (use set for O(1) lookup)
    image_files = [f for f in files if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS]
    image_set = set(image_files)
    other_files = [f for f in files if f not in image_set]
    
    total = len(files)
    
    # Send progress after scanning
    if progress_callback:
        progress_callback(0, total, f"Found {total} files. Loading AI model...")
    
    # Pre-load CLIP model before starting
    if image_files:
        try:
            get_model()  # Load model now so first image isn't slow
        except Exception as e:
            print(f"Error loading model: {e}")
    
    # Group images by person if requested
    person_groups = {}
    path_to_person = {}  # O(1) lookup: path -> person_id
    if group_by_person and image_files:
        if progress_callback:
            progress_callback(0, total, "Analyzing faces for grouping (this may take a while)...")
        person_groups = group_faces_by_person(image_files)
        # Build reverse lookup for O(1) person finding (skip group photos and no-face)
        for pid, paths in person_groups.items():
            if pid in ("No_Face_Detected", "Group_Photos"):
                continue
            if len(paths) >= MIN_FACES_FOR_PERSON_FOLDER:
                for p in paths:
                    path_to_person[p] = pid
        stats["persons_found"] = len([p for p in person_groups.keys() if p not in ("No_Face_Detected", "Group_Photos")])
        print(f"\nFound {stats['persons_found']} unique persons")

    # Process images with person grouping
    for i, path in enumerate(tqdm(image_files, desc="Organizing images", disable=progress_callback is not None)):
        if progress_callback:
            progress_callback(i + 1, total, os.path.basename(path))

        try:
            scores = analyze_image(path)
            gender = classify_image(scores)

            # Detect faces and classify if this is a group photo
            num_faces = detect_faces(path)
            has_face = num_faces > 0
            is_group = num_faces >= FACE_GROUP_MIN
            year = get_year(path, is_image=True)

            # Find person_id if grouped (O(1) lookup); do not assign for group photos
            person_id = None
            if group_by_person and not is_group:
                person_id = path_to_person.get(path)

            # Route to Others if no face, to Image Group folder if group, else normal image handling
            if not has_face:
                dest_dir_path = os.path.join(target_dir, OTHERS_FOLDER)
                top_category = OTHERS_FOLDER
            elif is_group:
                dest_dir_path = _dest_image(target_dir, gender, has_face, year, None, is_group=True)
                top_category = IMAGE_FOLDER
                stats["group_photos"] = stats.get("group_photos", 0) + 1
            else:
                dest_dir_path = _dest_image(target_dir, gender, has_face, year, person_id, is_group=False)
                top_category = IMAGE_FOLDER

            if not dry_run:
                if move_file(path, dest_dir_path):
                    stats["moved"] += 1
                else:
                    stats["skipped"] += 1
            else:
                stats["moved"] += 1

            stats["by_category"][top_category] = stats["by_category"].get(top_category, 0) + 1

            # Periodic memory cleanup to stay under 5-6GB
            if i > 0 and i % GC_INTERVAL == 0:
                clear_memory()

        except Exception as e:
            print(f"Error processing image {path}: {e}")
            stats["errors"] += 1

    # Process other files (videos, audio, others)
    for i, path in enumerate(tqdm(other_files, desc="Organizing other files", disable=progress_callback is not None)):
        if progress_callback:
            progress_callback(len(image_files) + i + 1, total, os.path.basename(path))

        ext = os.path.splitext(path)[1].lower()

        if ext in VIDEO_EXTENSIONS:
            top_category = VIDEO_FOLDER
            year = get_year(path, is_image=False)
            dest_dir_path = _dest_video(target_dir, year)
        elif ext in AUDIO_EXTENSIONS:
            top_category = AUDIO_FOLDER
            year = get_year(path, is_image=False)
            dest_dir_path = _dest_audio(target_dir, year)
        else:
            top_category = OTHERS_FOLDER
            dest_dir_path = os.path.join(target_dir, OTHERS_FOLDER)

        if not dry_run:
            if move_file(path, dest_dir_path):
                stats["moved"] += 1
            else:
                stats["skipped"] += 1
        else:
            stats["moved"] += 1
        stats["by_category"][top_category] = stats["by_category"].get(top_category, 0) + 1

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Organize files: Image (Men/Women, face, year), Video (year), Audio (year), Others."
    )
    parser.add_argument("directory", type=str, help="Directory to organize")
    parser.add_argument("--dry-run", action="store_true", help="Do not move files")
    parser.add_argument("--group-by-person", action="store_true", help="Group images by same person")
    args = parser.parse_args()

    stats = organize_directory(args.directory, dry_run=args.dry_run, group_by_person=args.group_by_person)

    if stats.get("error"):
        print(stats["error"], file=sys.stderr)
        sys.exit(1)

    print("\nDone.")
    print(f"  Moved: {stats['moved']}  Skipped: {stats['skipped']}  Errors: {stats['errors']}")
    if stats.get("persons_found"):
        print(f"  Unique persons found: {stats['persons_found']}")
    for cat, count in stats["by_category"].items():
        if count:
            print(f"  {cat}: {count}")


if __name__ == "__main__":
    main()
