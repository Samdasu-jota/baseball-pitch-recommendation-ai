# Setup Guide - Baseball Pitch Recommendation AI

Step-by-step guide to get your system up and running.

## Prerequisites

- Python 3.8 or higher
- macOS, Linux, or Windows
- At least 5GB free disk space
- Internet connection (for downloading videos)

## Installation Steps

### 1. Navigate to Project Directory

```bash
cd baseballpitch_recommendation_AI
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python3 -m venv venv

# Activate it
# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

You should see `(venv)` in your terminal prompt.

### 3. Install Dependencies

```bash
# Upgrade pip first
pip install --upgrade pip

# Install all dependencies
pip install -r requirements.txt
```

This will install:
- PyTorch (ML framework)
- MediaPipe (pose estimation)
- OpenCV (video processing)
- yt-dlp (YouTube downloading)
- FastAPI (backend API)
- And other supporting libraries

**Note:** Installation may take 5-10 minutes depending on your internet speed.

### 4. Verify Installation

Run this command to verify everything is installed:

```bash
python -c "import mediapipe; import cv2; import torch; import fastapi; print('✓ All dependencies installed successfully!')"
```

If you see the success message, you're ready to go!

## Quick Test

### Option 1: Test with Sample Data (Recommended First)

```bash
python quickstart.py
```

This will:
- Create sample pitcher data
- Run the recommendation engine
- Show you how the system works

### Option 2: Test with Real Data

1. Find a YouTube video of a pitcher (side view)
2. Run Python interactive mode:

```python
from src.database_builder import PitcherDatabase

# Initialize database
db = PitcherDatabase()

# Add a pitcher (replace with real URL!)
result = db.add_pitcher(
    name="Test Pitcher",
    video_url="https://youtube.com/watch?v=YOUR_VIDEO_ID",
    throws="right"
)

print(result)
```

## Using the System

### Method 1: Python Scripts

See `example_usage.py` for complete examples.

```python
# 1. Build pro database
from src.database_builder import PitcherDatabase
db = PitcherDatabase()
db.add_pitcher("Nolan Ryan", "youtube_url", "right")

# 2. Analyze user video
from src.pose_estimator import extract_pose_from_video
from src.feature_extractor import extract_pitching_features

poses = extract_pose_from_video("user_video.mp4")
features = extract_pitching_features("data/pose_data/video_pose.json")

# 3. Get recommendations
from src.recommender import get_recommendations
pro_db = db.get_all_features()
recommendations = get_recommendations(features, pro_db)

# 4. Display results
for rec in recommendations:
    print(f"{rec['rank']}. {rec['pitcher_name']}")
    print(f"   Similarity: {rec['similarity_score']:.1%}")
```

### Method 2: REST API

1. Start the API server:

```bash
python -m src.api
```

2. Open your browser to: http://localhost:8000/docs

3. You'll see interactive API documentation where you can:
   - Upload videos
   - Get recommendations
   - Manage the pitcher database

## Project Structure

```
baseballpitch_recommendation_AI/
├── src/                      # Main source code
│   ├── video_downloader.py   # Download YouTube videos
│   ├── video_processor.py    # Preprocess videos
│   ├── pose_estimator.py     # Extract body keypoints
│   ├── feature_extractor.py  # Calculate pitching mechanics
│   ├── database_builder.py   # Manage pro pitcher database
│   ├── recommender.py        # Recommendation engine
│   └── api.py               # FastAPI backend
├── data/                     # Data storage (created automatically)
│   ├── raw_videos/          # Downloaded videos
│   ├── processed_videos/    # Processed videos
│   ├── pose_data/           # Extracted poses (JSON)
│   └── pro_database/        # Pro pitcher database
├── requirements.txt         # Python dependencies
├── example_usage.py         # Usage examples
├── quickstart.py           # Quick test with sample data
└── claude.md               # Project tracker and notes
```

## Common Issues & Solutions

### Issue: "No module named 'mediapipe'"

**Solution:** Make sure virtual environment is activated and dependencies are installed:
```bash
source venv/bin/activate  # Activate venv
pip install -r requirements.txt
```

### Issue: "Cannot download video from YouTube"

**Solution:**
1. Check your internet connection
2. Verify the YouTube URL is correct
3. yt-dlp may need updating: `pip install --upgrade yt-dlp`

### Issue: "No pose detected in video"

**Solution:**
1. Ensure video is shot from side view
2. Pitcher should be clearly visible
3. Check video quality (minimum 480p recommended)
4. Make sure entire body is in frame

### Issue: API won't start

**Solution:**
1. Check if port 8000 is already in use
2. Try a different port: `uvicorn src.api:app --port 8001`
3. Make sure all dependencies are installed

## Next Steps

1. **Build Your Database**
   - Find 5-10 YouTube videos of professional pitchers
   - All should be side view
   - Add them using `database_builder.py`

2. **Test with User Video**
   - Record a pitching video (side view, from phone)
   - Upload and analyze
   - Get recommendations

3. **Explore & Learn**
   - Read through the code modules
   - Each module has extensive comments
   - Try modifying parameters to see effects

4. **Integrate with Mobile App**
   - Use the REST API endpoints
   - API documentation at `/docs` endpoint

## Learning Resources

- **MediaPipe Documentation:** https://google.github.io/mediapipe/
- **FastAPI Tutorial:** https://fastapi.tiangolo.com/tutorial/
- **OpenCV Python:** https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html
- **Machine Learning Basics:** https://scikit-learn.org/stable/tutorial/

## Getting Help

If you encounter issues:

1. Check `claude.md` for technical notes
2. Review code comments in each module
3. Each Python module has example usage at the bottom
4. Try the `quickstart.py` script first

## Performance Tips

- First video processing will be slower (MediaPipe initialization)
- Subsequent videos process faster
- Lower resolution videos = faster processing
- Mac M1/M2/M3 chips work well with this system
- For large databases (50+ pitchers), consider upgrading to SQLite

---

**You're all set!** Start with `quickstart.py` to see the system in action.
