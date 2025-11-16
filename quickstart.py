"""
Quick Start Script - Test the System with Sample Data

This script demonstrates the complete workflow with simulated data
so you can understand how the system works before adding real videos.

Run this first to verify everything is working!
"""

import numpy as np
from src.recommender import PitchingRecommender


def create_sample_features(name: str, variation: float = 0) -> dict:
    """
    Create sample pitching features for testing.

    Args:
        name: Pitcher name
        variation: Random variation to make pitchers different (0-1)

    Returns:
        Dictionary of pitching features
    """
    base = {
        'release_elbow_angle': 140 + (variation * 20),
        'release_arm_slot_height': 0.35 + (variation * 0.1),
        'release_extension': 0.75 + (variation * 0.1),
        'release_height': 0.40 + (variation * 0.05),
        'max_elbow_angle': 160 + (variation * 15),
        'max_hip_shoulder_separation': 45 + (variation * 20),
        'stride_length': 0.85 + (variation * 0.15),
        'stride_angle': 5 + (variation * 3),
        'knee_flexion': 130 + (variation * 15),
        'tempo': 0.65 + (variation * 0.15),
        'avg_hip_shoulder_separation': 35 + (variation * 10),
        'avg_arm_slot_height': 0.37 + (variation * 0.08),
        'normalized_stride': 0.90 + (variation * 0.10),
        'normalized_release_height': 0.38 + (variation * 0.05),
    }
    return base


def main():
    print("=" * 70)
    print("QUICK START - Testing with Sample Data")
    print("=" * 70)

    # Create sample pro database
    print("\nCreating sample professional pitcher database...")
    pro_database = [
        {
            'id': 'power_pitcher',
            'name': 'Power Pitcher (High Velocity)',
            'throws': 'right',
            'features': create_sample_features('power', variation=0.3)
        },
        {
            'id': 'control_pitcher',
            'name': 'Control Pitcher (Finesse)',
            'throws': 'right',
            'features': create_sample_features('control', variation=-0.2)
        },
        {
            'id': 'sidearmer',
            'name': 'Sidearm Specialist',
            'throws': 'right',
            'features': create_sample_features('side', variation=0.5)
        },
        {
            'id': 'lefty',
            'name': 'Left-Handed Ace',
            'throws': 'left',
            'features': create_sample_features('lefty', variation=0.1)
        },
        {
            'id': 'submarine',
            'name': 'Submarine Pitcher',
            'throws': 'right',
            'features': create_sample_features('sub', variation=0.8)
        },
    ]

    print(f"✓ Created {len(pro_database)} sample pitchers")
    for p in pro_database:
        print(f"  • {p['name']} ({p['throws']}-handed)")

    # Create sample user features (similar to power pitcher)
    print("\nCreating sample user features (similar to Power Pitcher)...")
    user_features = create_sample_features('user', variation=0.25)

    print("✓ User features created")
    print(f"  • Release elbow angle: {user_features['release_elbow_angle']:.1f}°")
    print(f"  • Hip-shoulder separation: {user_features['max_hip_shoulder_separation']:.1f}°")
    print(f"  • Normalized stride: {user_features['normalized_stride']:.2f}")

    # Get recommendations
    print("\n" + "=" * 70)
    print("GETTING RECOMMENDATIONS")
    print("=" * 70)

    recommender = PitchingRecommender(similarity_metric="cosine")
    recommendations = recommender.recommend(user_features, pro_database, top_k=3)

    # Display results
    print("\n" + recommender.format_recommendation_text(recommendations))

    # Explain what happened
    print("\n" + "=" * 70)
    print("WHAT JUST HAPPENED?")
    print("=" * 70)

    print("""
1. CREATED SAMPLE DATA
   → 5 professional pitchers with different mechanics
   → 1 user with mechanics similar to "Power Pitcher"

2. FEATURE COMPARISON
   → System converted features to numerical vectors
   → Calculated cosine similarity between user and each pro
   → Higher similarity = more similar mechanics

3. RECOMMENDATIONS
   → Top 3 most similar pitchers were selected
   → System analyzed which specific mechanics were similar
   → Generated coaching cues based on similarities

4. RESULTS
   → Notice "Power Pitcher" is ranked #1 (expected!)
   → Coaching cues highlight specific things to study
   → Notable differences warn about adaptation needs
    """)

    print("\n" + "=" * 70)
    print("TRY IT YOURSELF")
    print("=" * 70)

    print("""
Now that you've seen it work with sample data, try with real videos:

1. Find 3-5 YouTube videos of professional pitchers (side view)

2. Add them to database:
   from src.database_builder import PitcherDatabase
   db = PitcherDatabase()
   db.add_pitcher("Pitcher Name", "youtube_url", "right")

3. Process a user video:
   from src.pose_estimator import extract_pose_from_video
   from src.feature_extractor import extract_pitching_features

   poses = extract_pose_from_video("user_video.mp4")
   features = extract_pitching_features("pose_json_path")

4. Get recommendations:
   from src.recommender import get_recommendations
   pro_db = db.get_all_features()
   recommendations = get_recommendations(features, pro_db)

Or use the API:
   python -m src.api
   # Then visit http://localhost:8000/docs
    """)

    print("=" * 70)
    print("✓ Quick Start Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
