"""
FastAPI Backend for Baseball Pitch Recommendation System

This module provides REST API endpoints for:
- Uploading user videos or YouTube links
- Getting pitch recommendations
- Managing the pro pitcher database

Learning Notes:
- FastAPI is a modern Python web framework
- RESTful API: Uses HTTP methods (GET, POST) to interact
- Endpoints are functions decorated with @app.get() or @app.post()
- FastAPI automatically generates documentation at /docs
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl
from typing import List, Optional, Dict
import os
from pathlib import Path
import logging
import tempfile
import shutil

# Import our modules
from .video_downloader import VideoDownloader
from .pose_estimator import PoseEstimator
from .feature_extractor import PitchingFeatureExtractor
from .database_builder import PitcherDatabase
from .recommender import PitchingRecommender

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Baseball Pitch Recommendation API",
    description="Analyzes pitching mechanics and recommends professional pitchers to study",
    version="1.0.0"
)

# Add CORS middleware (allows requests from web browsers)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
downloader = VideoDownloader()
pose_estimator = PoseEstimator()
feature_extractor = PitchingFeatureExtractor()
recommender = PitchingRecommender(similarity_metric="cosine")
pitcher_db = PitcherDatabase()


# Request/Response Models (Pydantic schemas)
class YouTubeRequest(BaseModel):
    """Request model for YouTube video analysis."""
    video_url: HttpUrl
    is_right_handed: bool = True

    class Config:
        json_schema_extra = {
            "example": {
                "video_url": "https://youtube.com/watch?v=dQw4w9WgXcQ",
                "is_right_handed": True
            }
        }


class PitcherAddRequest(BaseModel):
    """Request model for adding a pro pitcher."""
    name: str
    video_url: HttpUrl
    throws: str = "right"
    metadata: Optional[Dict] = None

    class Config:
        json_schema_extra = {
            "example": {
                "name": "Nolan Ryan",
                "video_url": "https://youtube.com/watch?v=EXAMPLE",
                "throws": "right",
                "metadata": {"team": "Rangers", "era": "1990s"}
            }
        }


class RecommendationResponse(BaseModel):
    """Response model for recommendations."""
    rank: int
    pitcher_name: str
    throws: str
    similarity_score: float
    summary: str
    similar_mechanics: List[str]
    coaching_cues: List[str]
    notable_differences: List[str]


# API Endpoints

@app.get("/")
async def root():
    """
    Root endpoint - API information.
    """
    return {
        "message": "Baseball Pitch Recommendation API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "analyze_youtube": "POST /analyze/youtube",
            "analyze_upload": "POST /analyze/upload",
            "database_stats": "GET /database/stats",
            "add_pitcher": "POST /database/pitcher",
            "list_pitchers": "GET /database/pitchers"
        }
    }


@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    """
    return {
        "status": "healthy",
        "database_pitchers": len(pitcher_db.get_all_pitchers())
    }


@app.post("/analyze/youtube", response_model=Dict)
async def analyze_youtube_video(request: YouTubeRequest):
    """
    Analyze a YouTube video and get recommendations.

    This endpoint:
    1. Downloads the video from YouTube
    2. Extracts pose data
    3. Calculates pitching features
    4. Returns top 3 recommendations

    Args:
        request: YouTube video URL and handedness

    Returns:
        Dictionary with recommendations and analysis

    Example:
        ```
        POST /analyze/youtube
        {
            "video_url": "https://youtube.com/watch?v=VIDEO_ID",
            "is_right_handed": true
        }
        ```
    """
    try:
        logger.info(f"Analyzing YouTube video: {request.video_url}")

        # Step 1: Download video
        logger.info("Step 1: Downloading video...")
        download_result = downloader.download(str(request.video_url), filename="user_temp")

        if download_result['status'] != 'success':
            raise HTTPException(
                status_code=400,
                detail=f"Failed to download video: {download_result['message']}"
            )

        video_path = download_result['filepath']

        # Step 2: Extract pose
        logger.info("Step 2: Extracting pose...")
        poses = pose_estimator.process_video(video_path)

        detected_frames = sum(1 for p in poses if p.get('landmarks'))
        if detected_frames == 0:
            raise HTTPException(
                status_code=400,
                detail="No pose detected in video. Ensure pitcher is clearly visible from side view."
            )

        # Step 3: Extract features
        logger.info("Step 3: Extracting features...")
        user_features = feature_extractor.extract_sequence_features(
            poses,
            is_right_handed=request.is_right_handed
        )

        if not user_features:
            raise HTTPException(
                status_code=400,
                detail="Failed to extract pitching features from video."
            )

        # Step 4: Get recommendations
        logger.info("Step 4: Generating recommendations...")
        pro_database = pitcher_db.get_all_features()

        if not pro_database:
            raise HTTPException(
                status_code=503,
                detail="Pro pitcher database is empty. Please add pro pitchers first."
            )

        recommendations = recommender.recommend(user_features, pro_database, top_k=3)

        # Clean up temporary video file
        try:
            os.remove(video_path)
        except:
            pass

        logger.info("Analysis complete")

        return {
            "status": "success",
            "analysis": {
                "total_frames": len(poses),
                "detected_frames": detected_frames,
                "user_features": user_features
            },
            "recommendations": recommendations,
            "formatted_output": recommender.format_recommendation_text(recommendations)
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing video: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/upload")
async def analyze_uploaded_video(
    file: UploadFile = File(...),
    is_right_handed: bool = True
):
    """
    Analyze an uploaded video file and get recommendations.

    Args:
        file: Video file (MP4, AVI, MOV)
        is_right_handed: Whether pitcher is right-handed

    Returns:
        Dictionary with recommendations and analysis

    Example:
        ```
        POST /analyze/upload
        Form data:
            file: [video file]
            is_right_handed: true
        ```
    """
    try:
        logger.info(f"Analyzing uploaded video: {file.filename}")

        # Save uploaded file temporarily
        temp_dir = tempfile.mkdtemp()
        temp_path = os.path.join(temp_dir, file.filename)

        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Step 1: Extract pose
        logger.info("Step 1: Extracting pose...")
        poses = pose_estimator.process_video(temp_path)

        detected_frames = sum(1 for p in poses if p.get('landmarks'))
        if detected_frames == 0:
            raise HTTPException(
                status_code=400,
                detail="No pose detected in video. Ensure pitcher is clearly visible from side view."
            )

        # Step 2: Extract features
        logger.info("Step 2: Extracting features...")
        user_features = feature_extractor.extract_sequence_features(
            poses,
            is_right_handed=is_right_handed
        )

        if not user_features:
            raise HTTPException(
                status_code=400,
                detail="Failed to extract pitching features from video."
            )

        # Step 3: Get recommendations
        logger.info("Step 3: Generating recommendations...")
        pro_database = pitcher_db.get_all_features()

        if not pro_database:
            raise HTTPException(
                status_code=503,
                detail="Pro pitcher database is empty. Please add pro pitchers first."
            )

        recommendations = recommender.recommend(user_features, pro_database, top_k=3)

        # Clean up
        try:
            shutil.rmtree(temp_dir)
        except:
            pass

        logger.info("Analysis complete")

        return {
            "status": "success",
            "analysis": {
                "total_frames": len(poses),
                "detected_frames": detected_frames,
                "user_features": user_features
            },
            "recommendations": recommendations,
            "formatted_output": recommender.format_recommendation_text(recommendations)
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing video: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/database/stats")
async def get_database_stats():
    """
    Get professional pitcher database statistics.

    Returns:
        Dictionary with database stats
    """
    stats = pitcher_db.get_statistics()
    return stats


@app.get("/database/pitchers")
async def list_pitchers():
    """
    List all professional pitchers in database.

    Returns:
        List of pitcher names and IDs
    """
    pitchers = pitcher_db.get_all_pitchers()

    return {
        "total": len(pitchers),
        "pitchers": [
            {
                "id": p['id'],
                "name": p['name'],
                "throws": p.get('throws'),
                "added_date": p.get('added_date')
            }
            for p in pitchers
        ]
    }


@app.post("/database/pitcher")
async def add_pitcher(request: PitcherAddRequest, background_tasks: BackgroundTasks):
    """
    Add a professional pitcher to the database.

    This is a long-running operation (downloads + processes video).
    The operation runs in the background.

    Args:
        request: Pitcher information

    Returns:
        Status message

    Example:
        ```
        POST /database/pitcher
        {
            "name": "Nolan Ryan",
            "video_url": "https://youtube.com/watch?v=VIDEO_ID",
            "throws": "right",
            "metadata": {"team": "Rangers"}
        }
        ```
    """
    try:
        # Run in background to avoid timeout
        result = pitcher_db.add_pitcher(
            name=request.name,
            video_url=str(request.video_url),
            throws=request.throws,
            metadata=request.metadata
        )

        return result

    except Exception as e:
        logger.error(f"Error adding pitcher: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/database/pitcher/{pitcher_id}")
async def remove_pitcher(pitcher_id: str):
    """
    Remove a pitcher from the database.

    Args:
        pitcher_id: Unique pitcher ID

    Returns:
        Status message
    """
    success = pitcher_db.remove_pitcher(pitcher_id)

    if success:
        return {"status": "success", "message": f"Removed pitcher: {pitcher_id}"}
    else:
        raise HTTPException(status_code=404, detail=f"Pitcher not found: {pitcher_id}")


@app.get("/database/pitcher/{pitcher_id}")
async def get_pitcher_details(pitcher_id: str):
    """
    Get detailed information about a specific pitcher.

    Args:
        pitcher_id: Unique pitcher ID

    Returns:
        Pitcher details including features
    """
    pitcher = pitcher_db.get_pitcher_by_id(pitcher_id)

    if not pitcher:
        raise HTTPException(status_code=404, detail=f"Pitcher not found: {pitcher_id}")

    return pitcher


# Startup and shutdown events
@app.on_event("startup")
async def startup_event():
    """Initialize on startup."""
    logger.info("Baseball Pitch Recommendation API starting...")
    stats = pitcher_db.get_statistics()
    logger.info(f"Database loaded: {stats['total_pitchers']} pitchers")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down...")
    pitcher_db.close()
    pose_estimator.close()


# Run the API
if __name__ == "__main__":
    import uvicorn

    print("=" * 70)
    print("Baseball Pitch Recommendation API")
    print("=" * 70)
    print("\nStarting server...")
    print("API Documentation: http://localhost:8000/docs")
    print("API Base URL: http://localhost:8000")
    print("\nPress Ctrl+C to stop")
    print("=" * 70)

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
