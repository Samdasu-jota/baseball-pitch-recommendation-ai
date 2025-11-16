"""
Example Usage Script for Baseball Pitch Recommendation System

This script demonstrates how to use the system end-to-end.
Follow along to learn how each component works.

Before running:
1. Install dependencies: pip install -r requirements.txt
2. Replace placeholder URLs with real YouTube pitching videos
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.database_builder import PitcherDatabase
from src.recommender import PitchingRecommender


def main():
    print("=" * 70)
    print("BASEBALL PITCH RECOMMENDATION SYSTEM - EXAMPLE USAGE")
    print("=" * 70)

    # ========================================================================
    # STEP 1: Build Professional Pitcher Database
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 1: Building Professional Pitcher Database")
    print("="*70)

    db = PitcherDatabase()

    # Check if database already has pitchers
    stats = db.get_statistics()
    print(f"\nCurrent database: {stats['total_pitchers']} pitchers")

    if stats['total_pitchers'] == 0:
        print("\nDatabase is empty. Let's add some professional pitchers!")
        print("Note: Replace these URLs with real YouTube pitching videos\n")

        # Example pitchers to add (REPLACE WITH REAL URLS!)
        pro_pitchers = [
            {
                "name": "Justin Verlander",
                "video_url": "https://youtube.com/watch?v=REPLACE_WITH_REAL_URL_1",
                "throws": "right",
                "metadata": {"team": "Astros", "note": "Power pitcher, high arm slot"}
            },
            {
                "name": "Clayton Kershaw",
                "video_url": "https://youtube.com/watch?v=REPLACE_WITH_REAL_URL_2",
                "throws": "left",
                "metadata": {"team": "Dodgers", "note": "Control pitcher, 3/4 arm slot"}
            },
            {
                "name": "Jacob deGrom",
                "video_url": "https://youtube.com/watch?v=REPLACE_WITH_REAL_URL_3",
                "throws": "right",
                "metadata": {"team": "Rangers", "note": "High velocity, excellent mechanics"}
            },
        ]

        print("⚠️  WARNING: This script contains placeholder YouTube URLs.")
        print("Please edit example_usage.py and replace with real pitching videos.")
        print("\nTo add pitchers manually, use:")
        print("  db.add_pitcher('Name', 'youtube_url', 'right')")
        print("\nSkipping database build for now...")

        # Uncomment below to actually add pitchers (after replacing URLs)
        # for pitcher in pro_pitchers:
        #     print(f"\nAdding {pitcher['name']}...")
        #     result = db.add_pitcher(
        #         name=pitcher['name'],
        #         video_url=pitcher['video_url'],
        #         throws=pitcher['throws'],
        #         metadata=pitcher['metadata']
        #     )
        #     print(f"Status: {result['status']}")
        #     if result['status'] == 'success':
        #         print(f"✓ Successfully added {pitcher['name']}")
        #     else:
        #         print(f"✗ Failed: {result['message']}")

    else:
        print("\nDatabase already contains pitchers:")
        pitchers = db.get_all_pitchers()
        for p in pitchers[:5]:  # Show first 5
            print(f"  • {p['name']} ({p['throws']}-handed)")

    # ========================================================================
    # STEP 2: Analyze a User's Pitching Video
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 2: Analyze User's Pitching Video")
    print("="*70)

    print("\nTo analyze a user's video, you have two options:")
    print("\nOption A: YouTube URL")
    print("-" * 70)
    print("from src.video_downloader import download_video")
    print("from src.pose_estimator import extract_pose_from_video")
    print("from src.feature_extractor import extract_pitching_features")
    print("")
    print("# Download and process")
    print("user_video = download_video('https://youtube.com/watch?v=USER_VIDEO')")
    print("poses = extract_pose_from_video(user_video)")
    print("user_features = extract_pitching_features('data/pose_data/[video]_pose.json')")

    print("\nOption B: Local video file")
    print("-" * 70)
    print("from src.pose_estimator import extract_pose_from_video")
    print("from src.feature_extractor import extract_pitching_features")
    print("")
    print("poses = extract_pose_from_video('/path/to/user/video.mp4')")
    print("user_features = extract_pitching_features('data/pose_data/[video]_pose.json')")

    # ========================================================================
    # STEP 3: Get Recommendations
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 3: Get Recommendations")
    print("="*70)

    print("\nOnce you have user_features, get recommendations:")
    print("-" * 70)
    print("from src.recommender import get_recommendations")
    print("")
    print("# Get pro database")
    print("pro_database = db.get_all_features()")
    print("")
    print("# Get top 3 recommendations")
    print("recommendations = get_recommendations(user_features, pro_database)")
    print("")
    print("# Display results")
    print("for rec in recommendations:")
    print("    print(f\"{rec['rank']}. {rec['pitcher_name']} - {rec['similarity_score']:.1%}\")")
    print("    print(f\"   Similar: {', '.join(rec['similar_mechanics'])}\")")
    print("    print(f\"   Coaching cue: {rec['coaching_cues'][0]}\")")

    # ========================================================================
    # STEP 4: Using the API (Alternative)
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 4: Using the API (Alternative Approach)")
    print("="*70)

    print("\nInstead of using Python directly, you can use the REST API:")
    print("-" * 70)
    print("1. Start the API server:")
    print("   python -m src.api")
    print("")
    print("2. Visit http://localhost:8000/docs for interactive documentation")
    print("")
    print("3. Send requests using curl or any HTTP client:")
    print("")
    print("   # Analyze YouTube video")
    print("   curl -X POST 'http://localhost:8000/analyze/youtube' \\")
    print("     -H 'Content-Type: application/json' \\")
    print("     -d '{\"video_url\": \"https://youtube.com/watch?v=VIDEO_ID\", \"is_right_handed\": true}'")
    print("")
    print("   # Add pro pitcher")
    print("   curl -X POST 'http://localhost:8000/database/pitcher' \\")
    print("     -H 'Content-Type: application/json' \\")
    print("     -d '{\"name\": \"Pitcher Name\", \"video_url\": \"URL\", \"throws\": \"right\"}'")
    print("")
    print("   # Get database stats")
    print("   curl http://localhost:8000/database/stats")

    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "="*70)
    print("SUMMARY - Complete Workflow")
    print("="*70)

    print("""
1. BUILD DATABASE (One-time setup)
   → Add 5-50 professional pitcher videos
   → System processes each: download → pose estimation → feature extraction
   → Features saved to database

2. ANALYZE USER VIDEO
   → User uploads video or provides YouTube link
   → Extract pose keypoints (33 body landmarks per frame)
   → Calculate pitching mechanics features:
     • Arm slot and angles
     • Hip-shoulder separation
     • Stride length
     • Release point
     • Tempo/timing

3. GET RECOMMENDATIONS
   → Compare user features to all pro pitchers
   → Rank by similarity (cosine similarity)
   → Generate top 3 matches with:
     • Similarity score
     • Similar mechanics
     • Coaching cues (what to study)
     • Notable differences (what to watch out for)

4. LEARN & IMPROVE
   → User watches recommended pro pitcher videos
   → Focuses on specific coaching cues
   → Practices and records new video
   → Repeats process to track improvement
    """)

    print("="*70)
    print("Next Steps:")
    print("  1. Replace placeholder URLs with real pitching videos")
    print("  2. Run: pip install -r requirements.txt")
    print("  3. Build your pro pitcher database")
    print("  4. Test with a user video")
    print("  5. Start the API for mobile app integration")
    print("="*70)

    # Clean up
    db.close()


if __name__ == "__main__":
    main()
