# Baseball Pitch Recommendation AI

An AI/ML system that analyzes baseball pitching mechanics and recommends professional pitcher videos for learning and improvement.

## Overview

This system uses pose estimation and machine learning to:
1. Analyze a user's pitching video (uploaded or YouTube link)
2. Extract biomechanical features (arm slot, hip-shoulder separation, stride, release point, tempo)
3. Compare against a database of professional pitchers
4. Recommend the top 3 most similar pro pitchers with detailed coaching insights

## Technical Approach

### Pose Estimation Pipeline
- **MediaPipe**: Extracts 33 body keypoints from video frames
- **Feature Engineering**: Calculates pitching-specific mechanics from keypoints
- **Similarity Matching**: Compares user features against pro database
- **Recommendation Engine**: Ranks and explains top matches

### Key Features Analyzed
1. **Arm Slot/Angle**: Shoulder-elbow-wrist angles through delivery
2. **Hip-Shoulder Separation**: Rotation timing for power generation
3. **Stride Length**: Distance and direction from leg lift to foot plant
4. **Release Point**: Hand position at ball release
5. **Tempo/Timing**: Delivery speed and acceleration patterns

## Project Structure

```
baseballpitch_recommendation_AI/
├── claude.md                 # Project tracker and progress log
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
├── data/
│   ├── raw_videos/          # Downloaded YouTube videos
│   ├── processed_videos/    # Preprocessed video frames
│   ├── pose_data/           # Extracted pose keypoints (JSON/NPY)
│   └── pro_database/        # Professional pitcher features database
├── src/
│   ├── __init__.py
│   ├── video_downloader.py  # YouTube download with yt-dlp
│   ├── video_processor.py   # Video preprocessing and frame extraction
│   ├── pose_estimator.py    # MediaPipe pose detection
│   ├── feature_extractor.py # Calculate pitching mechanics features
│   ├── database_builder.py  # Build and manage pro pitcher database
│   ├── recommender.py       # Recommendation engine
│   └── api.py               # Backend API (FastAPI)
├── notebooks/               # Jupyter notebooks for experimentation
├── tests/                   # Unit tests
└── models/                  # Saved models (if needed)
```

## Setup Instructions

### 1. Prerequisites
- Python 3.8+ (Python 3.10+ recommended)
- macOS, Linux, or Windows
- At least 5GB free disk space (for videos and pose data)

### 2. Create Virtual Environment

```bash
# Navigate to project directory
cd baseballpitch_recommendation_AI

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -c "import mediapipe; import cv2; import torch; print('All dependencies installed successfully!')"
```

## Usage

### Quick Start (Coming Soon)

```python
from src.video_downloader import download_video
from src.pose_estimator import extract_pose
from src.recommender import get_recommendations

# Download and analyze user video
user_video = download_video("https://youtube.com/watch?v=USER_VIDEO_ID")
user_features = extract_pose(user_video)

# Get top 3 recommendations
recommendations = get_recommendations(user_features)

for i, rec in enumerate(recommendations, 1):
    print(f"\n{i}. {rec['pitcher_name']}")
    print(f"   Similarity: {rec['similarity_score']:.2%}")
    print(f"   Key similarities: {rec['similar_mechanics']}")
    print(f"   Coaching cues: {rec['coaching_cues']}")
```

### API Usage (Coming Soon)

```bash
# Start the API server
uvicorn src.api:app --reload

# Send request
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{"video_url": "https://youtube.com/watch?v=USER_VIDEO_ID"}'
```

## Development Status

### Current Phase: Phase 1 - Project Setup ✅
- [x] Project structure created
- [x] Dependencies defined
- [x] Documentation initialized

### Next Steps: Phase 2 - Video Processing
- [ ] YouTube video downloader
- [ ] Video preprocessing utilities
- [ ] Frame extraction and normalization

See [claude.md](claude.md) for detailed progress tracking and technical decisions.

## Technical Requirements

### Video Specifications
- **Camera Angle**: Side view (perpendicular to pitcher)
- **Format**: MP4, AVI, MOV (will be standardized)
- **Resolution**: Minimum 480p (720p+ recommended)
- **Duration**: 5-30 seconds (full pitch delivery)
- **Quality**: Clear view of entire body throughout pitch

### Database
- **MVP**: 50 professional pitcher videos
- **Production**: 300+ professional pitcher videos
- **Storage**: JSON format for features, video files stored separately

## Machine Learning Details

### Pose Estimation
- **Model**: MediaPipe Pose (BlazePose)
- **Keypoints**: 33 body landmarks (3D coordinates)
- **Processing**: Per-frame extraction across pitch sequence

### Feature Engineering
Features are normalized and vectorized for comparison:
- Angular measurements (degrees)
- Distance measurements (normalized by height)
- Temporal measurements (frames, velocities)

### Similarity Metrics
- **Primary**: Cosine similarity (0-1, higher = more similar)
- **Alternative**: Euclidean distance
- **Future**: Dynamic Time Warping (DTW) for sequence alignment

## Learning Resources

This project is designed to be educational for ML beginners:

- **Pose Estimation**: See how computer vision extracts body keypoints
- **Feature Engineering**: Learn to convert raw data into meaningful metrics
- **Similarity Matching**: Understand distance metrics and recommendations
- **API Development**: Build a production-ready backend

Check [claude.md](claude.md) for detailed learning notes and explanations.

## Contributing

This is a learning project. Contributions, suggestions, and improvements are welcome!

## Future Enhancements

- [ ] Support for front-view and 3/4-view angles
- [ ] Real-time video analysis
- [ ] Detailed biomechanical reports with visualizations
- [ ] Injury risk assessment
- [ ] Progressive training recommendations
- [ ] Mobile app integration
- [ ] Expand to other baseball mechanics (hitting, fielding)

## License

MIT License (to be added)

## Contact

For questions or feedback about this project, please open an issue.

---

**Note**: This is an MVP in active development. Features and documentation will be updated regularly.
