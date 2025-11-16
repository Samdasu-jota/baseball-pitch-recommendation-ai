"""
Professional Pitcher Database Builder

This module builds and manages the database of professional pitcher videos and features.
It processes pro pitcher videos to create a searchable database for recommendations.

Learning Notes:
- The database stores features (not raw videos) for fast comparison
- Each entry contains: pitcher info + extracted features
- Uses JSON for MVP (easy to read/debug), can upgrade to SQLite later
"""

import json
from pathlib import Path
from typing import List, Dict, Optional
import logging
from datetime import datetime

# Import our modules
from .video_downloader import VideoDownloader
from .video_processor import VideoProcessor
from .pose_estimator import PoseEstimator
from .feature_extractor import PitchingFeatureExtractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PitcherDatabase:
    """
    Manages the professional pitcher database.

    Database structure:
    {
        "version": "1.0",
        "created": "2025-01-15",
        "total_pitchers": 50,
        "pitchers": [
            {
                "id": "unique_id",
                "name": "Sandy Koufax",
                "throws": "left",
                "video_url": "youtube_url",
                "features": {...},
                "metadata": {...}
            },
            ...
        ]
    }
    """

    def __init__(self, db_path: str = "data/pro_database/pitchers.json"):
        """
        Initialize the database manager.

        Args:
            db_path: Path to database JSON file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.downloader = VideoDownloader()
        self.video_processor = VideoProcessor()
        self.pose_estimator = PoseEstimator()
        self.feature_extractor = PitchingFeatureExtractor()

        # Load existing database or create new
        self.database = self.load_database()

        logger.info(f"PitcherDatabase initialized: {len(self.database.get('pitchers', []))} pitchers")

    def load_database(self) -> Dict:
        """
        Load existing database or create new one.

        Returns:
            Database dictionary
        """
        if self.db_path.exists():
            with open(self.db_path, 'r') as f:
                db = json.load(f)
            logger.info(f"Loaded existing database: {len(db.get('pitchers', []))} pitchers")
            return db
        else:
            logger.info("Creating new database")
            return {
                "version": "1.0",
                "created": datetime.now().isoformat(),
                "total_pitchers": 0,
                "pitchers": []
            }

    def save_database(self):
        """Save database to file."""
        self.database['total_pitchers'] = len(self.database['pitchers'])
        self.database['last_updated'] = datetime.now().isoformat()

        with open(self.db_path, 'w') as f:
            json.dump(self.database, f, indent=2)

        logger.info(f"Database saved: {self.database['total_pitchers']} pitchers")

    def add_pitcher(self, name: str, video_url: str, throws: str = "right",
                   metadata: Optional[Dict] = None) -> Dict:
        """
        Add a professional pitcher to the database.

        This function:
        1. Downloads the video from YouTube
        2. Extracts pose data
        3. Calculates features
        4. Adds to database

        Args:
            name: Pitcher's name
            video_url: YouTube URL of pitching video
            throws: "right" or "left"
            metadata: Optional additional info (team, era, pitch type, etc.)

        Returns:
            Dictionary with result status

        Example:
            >>> db = PitcherDatabase()
            >>> result = db.add_pitcher(
            ...     "Nolan Ryan",
            ...     "https://youtube.com/watch?v=VIDEO_ID",
            ...     throws="right",
            ...     metadata={"team": "Rangers", "era": "1990s"}
            ... )
        """
        logger.info(f"Adding pitcher: {name}")

        try:
            # Generate unique ID
            pitcher_id = name.lower().replace(" ", "_")

            # Check if already exists
            existing = self.get_pitcher_by_id(pitcher_id)
            if existing:
                logger.warning(f"Pitcher {name} already exists in database")
                return {
                    'status': 'exists',
                    'message': f"Pitcher {name} already in database",
                    'pitcher_id': pitcher_id
                }

            # Step 1: Download video
            logger.info(f"Downloading video for {name}...")
            download_result = self.downloader.download(
                video_url,
                filename=pitcher_id
            )

            if download_result['status'] != 'success':
                return {
                    'status': 'error',
                    'message': f"Failed to download video: {download_result['message']}",
                    'pitcher_id': pitcher_id
                }

            video_path = download_result['filepath']

            # Step 2: Extract pose
            logger.info(f"Extracting pose for {name}...")
            pose_save_path = f"data/pose_data/{pitcher_id}_pose.json"
            poses = self.pose_estimator.process_video(video_path, pose_save_path)

            # Step 3: Extract features
            logger.info(f"Extracting features for {name}...")
            is_right_handed = (throws.lower() == "right")
            features = self.feature_extractor.extract_sequence_features(
                poses,
                is_right_handed
            )

            if not features:
                return {
                    'status': 'error',
                    'message': "Failed to extract features from video",
                    'pitcher_id': pitcher_id
                }

            # Save features
            feature_save_path = f"data/pose_data/{pitcher_id}_features.json"
            self.feature_extractor.save_features(features, feature_save_path)

            # Step 4: Add to database
            pitcher_entry = {
                'id': pitcher_id,
                'name': name,
                'throws': throws,
                'video_url': video_url,
                'video_path': video_path,
                'pose_path': pose_save_path,
                'features': features,
                'metadata': metadata or {},
                'added_date': datetime.now().isoformat()
            }

            self.database['pitchers'].append(pitcher_entry)
            self.save_database()

            logger.info(f"Successfully added {name} to database")

            return {
                'status': 'success',
                'message': f"Successfully added {name}",
                'pitcher_id': pitcher_id,
                'features': features
            }

        except Exception as e:
            logger.error(f"Error adding pitcher {name}: {str(e)}")
            return {
                'status': 'error',
                'message': str(e),
                'pitcher_id': pitcher_id
            }

    def add_pitchers_batch(self, pitchers: List[Dict]) -> List[Dict]:
        """
        Add multiple pitchers to database.

        Args:
            pitchers: List of pitcher dictionaries with:
                - name: str
                - video_url: str
                - throws: str (optional, defaults to "right")
                - metadata: dict (optional)

        Returns:
            List of result dictionaries

        Example:
            >>> pitchers = [
            ...     {"name": "Pitcher 1", "video_url": "url1", "throws": "right"},
            ...     {"name": "Pitcher 2", "video_url": "url2", "throws": "left"},
            ... ]
            >>> results = db.add_pitchers_batch(pitchers)
        """
        results = []

        for pitcher_data in pitchers:
            result = self.add_pitcher(
                name=pitcher_data['name'],
                video_url=pitcher_data['video_url'],
                throws=pitcher_data.get('throws', 'right'),
                metadata=pitcher_data.get('metadata')
            )
            results.append(result)

        successful = sum(1 for r in results if r['status'] == 'success')
        logger.info(f"Batch complete: {successful}/{len(pitchers)} successful")

        return results

    def get_pitcher_by_id(self, pitcher_id: str) -> Optional[Dict]:
        """
        Get pitcher data by ID.

        Args:
            pitcher_id: Unique pitcher ID

        Returns:
            Pitcher dictionary or None if not found
        """
        for pitcher in self.database.get('pitchers', []):
            if pitcher['id'] == pitcher_id:
                return pitcher
        return None

    def get_pitcher_by_name(self, name: str) -> Optional[Dict]:
        """
        Get pitcher data by name.

        Args:
            name: Pitcher name

        Returns:
            Pitcher dictionary or None if not found
        """
        name_lower = name.lower()
        for pitcher in self.database.get('pitchers', []):
            if pitcher['name'].lower() == name_lower:
                return pitcher
        return None

    def get_all_pitchers(self) -> List[Dict]:
        """
        Get all pitchers in database.

        Returns:
            List of pitcher dictionaries
        """
        return self.database.get('pitchers', [])

    def get_all_features(self) -> List[Dict]:
        """
        Get features for all pitchers (for similarity comparison).

        Returns:
            List of dictionaries with id, name, and features
        """
        features_list = []
        for pitcher in self.database.get('pitchers', []):
            features_list.append({
                'id': pitcher['id'],
                'name': pitcher['name'],
                'throws': pitcher['throws'],
                'features': pitcher['features']
            })
        return features_list

    def search_pitchers(self, query: str) -> List[Dict]:
        """
        Search pitchers by name.

        Args:
            query: Search query

        Returns:
            List of matching pitchers
        """
        query_lower = query.lower()
        matches = []

        for pitcher in self.database.get('pitchers', []):
            if query_lower in pitcher['name'].lower():
                matches.append(pitcher)

        return matches

    def remove_pitcher(self, pitcher_id: str) -> bool:
        """
        Remove a pitcher from database.

        Args:
            pitcher_id: Pitcher ID to remove

        Returns:
            True if removed, False if not found
        """
        pitchers = self.database.get('pitchers', [])
        initial_count = len(pitchers)

        self.database['pitchers'] = [p for p in pitchers if p['id'] != pitcher_id]

        if len(self.database['pitchers']) < initial_count:
            self.save_database()
            logger.info(f"Removed pitcher: {pitcher_id}")
            return True
        else:
            logger.warning(f"Pitcher not found: {pitcher_id}")
            return False

    def get_statistics(self) -> Dict:
        """
        Get database statistics.

        Returns:
            Dictionary with stats
        """
        pitchers = self.database.get('pitchers', [])

        right_handed = sum(1 for p in pitchers if p.get('throws') == 'right')
        left_handed = sum(1 for p in pitchers if p.get('throws') == 'left')

        return {
            'total_pitchers': len(pitchers),
            'right_handed': right_handed,
            'left_handed': left_handed,
            'database_path': str(self.db_path),
            'created': self.database.get('created'),
            'last_updated': self.database.get('last_updated')
        }

    def close(self):
        """Release resources."""
        self.pose_estimator.close()


# Example usage
if __name__ == "__main__":
    """
    Test the database builder.
    """
    print("=" * 60)
    print("Professional Pitcher Database Builder - Test Mode")
    print("=" * 60)

    db = PitcherDatabase()

    # Show statistics
    stats = db.get_statistics()
    print(f"\nDatabase Statistics:")
    print(f"  Total pitchers: {stats['total_pitchers']}")
    print(f"  Right-handed: {stats['right_handed']}")
    print(f"  Left-handed: {stats['left_handed']}")

    # Example: Add a pitcher
    # result = db.add_pitcher(
    #     name="Test Pitcher",
    #     video_url="https://youtube.com/watch?v=VIDEO_ID",
    #     throws="right",
    #     metadata={"team": "Test Team", "note": "Sample pitcher"}
    # )
    # print(f"\nAdd result: {result}")

    # Example: Add multiple pitchers
    # pitchers_to_add = [
    #     {
    #         "name": "Pitcher 1",
    #         "video_url": "url1",
    #         "throws": "right",
    #         "metadata": {"team": "Team A"}
    #     },
    #     {
    #         "name": "Pitcher 2",
    #         "video_url": "url2",
    #         "throws": "left"
    #     }
    # ]
    # results = db.add_pitchers_batch(pitchers_to_add)

    db.close()

    print("\nTo test, uncomment the example code and provide YouTube URLs.")
    print("\nUsage:")
    print("  from src.database_builder import PitcherDatabase")
    print("  db = PitcherDatabase()")
    print("  db.add_pitcher('Name', 'youtube_url', 'right')")
