"""
Feature Engineering Module for Baseball Pitching Mechanics

This module calculates baseball-specific biomechanical features from pose data.
It converts raw pose keypoints into meaningful pitching mechanics metrics.

Features Extracted:
1. Arm Slot/Angle: Shoulder-elbow-wrist angles
2. Hip-Shoulder Separation: Rotation timing
3. Stride Length: Distance from leg lift to foot plant
4. Release Point: Hand position at release
5. Tempo/Timing: Delivery speed and rhythm

Learning Notes:
- We use basic geometry (angles, distances) to measure pitching mechanics
- Features are normalized (made comparable across different pitcher sizes)
- Time-series features capture the motion sequence
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
import json
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PitchingFeatureExtractor:
    """
    Extracts biomechanical features from pose data for pitching analysis.

    This class calculates:
    - Joint angles (elbow, shoulder, hip, knee)
    - Body segment distances and ratios
    - Temporal features (timing, velocity)
    - Normalized measurements for fair comparison
    """

    def __init__(self):
        """
        Initialize the feature extractor.

        Landmark indices (MediaPipe Pose):
        - Nose: 0
        - Shoulders: 11 (left), 12 (right)
        - Elbows: 13 (left), 14 (right)
        - Wrists: 15 (left), 16 (right)
        - Hips: 23 (left), 24 (right)
        - Knees: 25 (left), 26 (right)
        - Ankles: 27 (left), 28 (right)
        """
        self.landmark_indices = {
            'nose': 0,
            'left_shoulder': 11,
            'right_shoulder': 12,
            'left_elbow': 13,
            'right_elbow': 14,
            'left_wrist': 15,
            'right_wrist': 16,
            'left_hip': 23,
            'right_hip': 24,
            'left_knee': 25,
            'right_knee': 26,
            'left_ankle': 27,
            'right_ankle': 28,
        }

        logger.info("PitchingFeatureExtractor initialized")

    def calculate_angle(self, point1: Dict, point2: Dict, point3: Dict) -> float:
        """
        Calculate angle between three points (in degrees).

        Args:
            point1: First point (e.g., shoulder)
            point2: Middle point/vertex (e.g., elbow)
            point3: Third point (e.g., wrist)

        Returns:
            Angle in degrees (0-180)

        Learning Note:
            This uses vector mathematics:
            1. Create vectors from point2 to point1 and point3
            2. Calculate angle using dot product formula
            3. Convert from radians to degrees

        Example:
            For elbow angle: shoulder -> elbow <- wrist
            >>> angle = extractor.calculate_angle(shoulder, elbow, wrist)
        """
        # Convert to numpy arrays for easier calculation
        p1 = np.array([point1['x'], point1['y'], point1['z']])
        p2 = np.array([point2['x'], point2['y'], point2['z']])
        p3 = np.array([point3['x'], point3['y'], point3['z']])

        # Create vectors
        vector1 = p1 - p2
        vector2 = p3 - p2

        # Calculate angle using dot product
        # angle = arccos((v1 · v2) / (|v1| * |v2|))
        dot_product = np.dot(vector1, vector2)
        magnitude1 = np.linalg.norm(vector1)
        magnitude2 = np.linalg.norm(vector2)

        # Avoid division by zero
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0

        # Calculate angle in radians, then convert to degrees
        cos_angle = dot_product / (magnitude1 * magnitude2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Ensure valid range
        angle_rad = np.arccos(cos_angle)
        angle_deg = np.degrees(angle_rad)

        return float(angle_deg)

    def calculate_distance(self, point1: Dict, point2: Dict) -> float:
        """
        Calculate Euclidean distance between two points.

        Args:
            point1: First point
            point2: Second point

        Returns:
            Distance (in normalized coordinates)
        """
        p1 = np.array([point1['x'], point1['y'], point1['z']])
        p2 = np.array([point2['x'], point2['y'], point2['z']])

        return float(np.linalg.norm(p1 - p2))

    def get_pitcher_height(self, landmarks: List[Dict]) -> float:
        """
        Estimate pitcher's height from landmarks (for normalization).

        Uses distance from nose to ankle as proxy for height.

        Args:
            landmarks: List of 33 landmarks

        Returns:
            Estimated height in normalized coordinates
        """
        nose = landmarks[self.landmark_indices['nose']]
        # Use average of both ankles
        left_ankle = landmarks[self.landmark_indices['left_ankle']]
        right_ankle = landmarks[self.landmark_indices['right_ankle']]

        avg_ankle = {
            'x': (left_ankle['x'] + right_ankle['x']) / 2,
            'y': (left_ankle['y'] + right_ankle['y']) / 2,
            'z': (left_ankle['z'] + right_ankle['z']) / 2,
        }

        return self.calculate_distance(nose, avg_ankle)

    def extract_arm_slot_features(self, landmarks: List[Dict], is_right_handed: bool = True) -> Dict:
        """
        Extract arm slot and arm angle features.

        Args:
            landmarks: List of 33 landmarks for a single frame
            is_right_handed: Whether pitcher is right-handed

        Returns:
            Dictionary with arm-related features:
                - elbow_angle: Shoulder-elbow-wrist angle
                - shoulder_angle: Horizontal angle of throwing shoulder
                - arm_slot_height: Vertical position of throwing hand
        """
        # Select throwing arm (right for RHP, left for LHP)
        if is_right_handed:
            shoulder = landmarks[self.landmark_indices['right_shoulder']]
            elbow = landmarks[self.landmark_indices['right_elbow']]
            wrist = landmarks[self.landmark_indices['right_wrist']]
        else:
            shoulder = landmarks[self.landmark_indices['left_shoulder']]
            elbow = landmarks[self.landmark_indices['left_elbow']]
            wrist = landmarks[self.landmark_indices['left_wrist']]

        # Calculate elbow angle (important for arm extension)
        elbow_angle = self.calculate_angle(shoulder, elbow, wrist)

        # Arm slot height (y-coordinate of wrist at release)
        # Lower y = higher arm slot (remember y=0 is top of frame)
        arm_slot_height = wrist['y']

        # Shoulder-elbow-wrist extension
        arm_extension = self.calculate_distance(shoulder, wrist)

        return {
            'elbow_angle': elbow_angle,
            'arm_slot_height': arm_slot_height,
            'arm_extension': arm_extension,
        }

    def extract_hip_shoulder_separation(self, landmarks: List[Dict]) -> Dict:
        """
        Extract hip-shoulder separation features.

        Hip-shoulder separation is the angular difference between hip and
        shoulder rotation - crucial for power generation.

        Args:
            landmarks: List of 33 landmarks

        Returns:
            Dictionary with rotation features
        """
        left_shoulder = landmarks[self.landmark_indices['left_shoulder']]
        right_shoulder = landmarks[self.landmark_indices['right_shoulder']]
        left_hip = landmarks[self.landmark_indices['left_hip']]
        right_hip = landmarks[self.landmark_indices['right_hip']]

        # Calculate shoulder line angle (in x-z plane)
        shoulder_vector = np.array([
            right_shoulder['x'] - left_shoulder['x'],
            right_shoulder['z'] - left_shoulder['z']
        ])
        shoulder_angle = np.arctan2(shoulder_vector[1], shoulder_vector[0])

        # Calculate hip line angle (in x-z plane)
        hip_vector = np.array([
            right_hip['x'] - left_hip['x'],
            right_hip['z'] - left_hip['z']
        ])
        hip_angle = np.arctan2(hip_vector[1], hip_vector[0])

        # Separation is the difference
        separation = abs(np.degrees(shoulder_angle - hip_angle))

        return {
            'hip_shoulder_separation': separation,
            'shoulder_rotation': np.degrees(shoulder_angle),
            'hip_rotation': np.degrees(hip_angle),
        }

    def extract_stride_features(self, landmarks: List[Dict]) -> Dict:
        """
        Extract stride length and direction features.

        Args:
            landmarks: List of 33 landmarks

        Returns:
            Dictionary with stride features
        """
        left_ankle = landmarks[self.landmark_indices['left_ankle']]
        right_ankle = landmarks[self.landmark_indices['right_ankle']]

        # Stride length (distance between feet)
        stride_length = self.calculate_distance(left_ankle, right_ankle)

        # Stride direction (angle of line connecting feet)
        stride_vector = np.array([
            right_ankle['x'] - left_ankle['x'],
            right_ankle['y'] - left_ankle['y']
        ])
        stride_angle = np.arctan2(stride_vector[1], stride_vector[0])

        # Knee flexion (indicates leg drive)
        left_knee = landmarks[self.landmark_indices['left_knee']]
        left_hip = landmarks[self.landmark_indices['left_hip']]
        knee_flexion = self.calculate_angle(left_hip, left_knee, left_ankle)

        return {
            'stride_length': stride_length,
            'stride_angle': np.degrees(stride_angle),
            'knee_flexion': knee_flexion,
        }

    def extract_release_point_features(self, landmarks: List[Dict], is_right_handed: bool = True) -> Dict:
        """
        Extract release point features.

        Args:
            landmarks: List of 33 landmarks at release
            is_right_handed: Whether pitcher is right-handed

        Returns:
            Dictionary with release point features
        """
        if is_right_handed:
            wrist = landmarks[self.landmark_indices['right_wrist']]
            shoulder = landmarks[self.landmark_indices['right_shoulder']]
        else:
            wrist = landmarks[self.landmark_indices['left_wrist']]
            shoulder = landmarks[self.landmark_indices['left_shoulder']]

        # Release height (y-coordinate)
        release_height = wrist['y']

        # Release distance from body (how far forward)
        release_extension = abs(wrist['z'] - shoulder['z'])

        # Lateral position (how far to side)
        release_lateral = abs(wrist['x'] - shoulder['x'])

        return {
            'release_height': release_height,
            'release_extension': release_extension,
            'release_lateral': release_lateral,
        }

    def extract_frame_features(self, landmarks: List[Dict], is_right_handed: bool = True) -> Dict:
        """
        Extract all features from a single frame.

        Args:
            landmarks: List of 33 landmarks
            is_right_handed: Whether pitcher is right-handed

        Returns:
            Dictionary with all features for this frame
        """
        if not landmarks or len(landmarks) != 33:
            return None

        features = {}

        # Get pitcher height for normalization
        height = self.get_pitcher_height(landmarks)
        features['pitcher_height'] = height

        # Extract each feature category
        features.update(self.extract_arm_slot_features(landmarks, is_right_handed))
        features.update(self.extract_hip_shoulder_separation(landmarks))
        features.update(self.extract_stride_features(landmarks))
        features.update(self.extract_release_point_features(landmarks, is_right_handed))

        return features

    def extract_sequence_features(self, poses: List[Dict], is_right_handed: bool = True) -> Dict:
        """
        Extract features from entire pitch sequence.

        This includes:
        - Key frame features (max arm cocking, release, follow-through)
        - Temporal features (timing, tempo)
        - Aggregate statistics (averages, ranges)

        Args:
            poses: List of pose dictionaries from video
            is_right_handed: Whether pitcher is right-handed

        Returns:
            Dictionary with sequence-level features
        """
        # Extract features from each frame
        frame_features = []
        for pose in poses:
            if pose.get('landmarks'):
                features = self.extract_frame_features(pose['landmarks'], is_right_handed)
                if features:
                    frame_features.append(features)

        if not frame_features:
            logger.error("No valid frames to extract features from")
            return None

        # Find key frames
        # Release point: Maximum arm extension
        arm_extensions = [f['arm_extension'] for f in frame_features]
        release_idx = np.argmax(arm_extensions)
        release_features = frame_features[release_idx]

        # Max external rotation: Maximum elbow angle
        elbow_angles = [f['elbow_angle'] for f in frame_features]
        max_rotation_idx = np.argmax(elbow_angles)

        # Max hip-shoulder separation
        separations = [f['hip_shoulder_separation'] for f in frame_features]
        max_separation_idx = np.argmax(separations)

        # Compile final feature vector
        sequence_features = {
            # Release point features
            'release_elbow_angle': release_features['elbow_angle'],
            'release_arm_slot_height': release_features['arm_slot_height'],
            'release_extension': release_features['arm_extension'],
            'release_height': release_features['release_height'],

            # Maximum values
            'max_elbow_angle': elbow_angles[max_rotation_idx],
            'max_hip_shoulder_separation': separations[max_separation_idx],

            # Stride features (at release)
            'stride_length': release_features['stride_length'],
            'stride_angle': release_features['stride_angle'],
            'knee_flexion': release_features['knee_flexion'],

            # Temporal features
            'total_frames': len(frame_features),
            'release_frame': release_idx,
            'tempo': release_idx / len(frame_features) if len(frame_features) > 0 else 0,

            # Averages
            'avg_hip_shoulder_separation': np.mean(separations),
            'avg_arm_slot_height': np.mean([f['arm_slot_height'] for f in frame_features]),

            # Normalized by height
            'normalized_stride': release_features['stride_length'] / release_features['pitcher_height'],
            'normalized_release_height': release_features['release_height'] / release_features['pitcher_height'],
        }

        return sequence_features

    def save_features(self, features: Dict, save_path: str):
        """Save features to JSON file."""
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

        with open(save_path, 'w') as f:
            json.dump(features, f, indent=2)

        logger.info(f"Saved features to {save_path}")

    def load_features(self, json_path: str) -> Dict:
        """Load features from JSON file."""
        with open(json_path, 'r') as f:
            features = json.load(f)

        logger.info(f"Loaded features from {json_path}")
        return features


# Convenience function
def extract_pitching_features(pose_json_path: str, is_right_handed: bool = True,
                             save_path: Optional[str] = None) -> Dict:
    """
    Extract pitching features from pose data.

    Args:
        pose_json_path: Path to pose JSON file
        is_right_handed: Whether pitcher is right-handed
        save_path: Optional path to save features

    Returns:
        Dictionary of features

    Example:
        >>> features = extract_pitching_features("data/pose_data/pitch_pose.json")
        >>> print(f"Release angle: {features['release_elbow_angle']:.1f}°")
    """
    extractor = PitchingFeatureExtractor()

    # Load poses
    with open(pose_json_path, 'r') as f:
        pose_data = json.load(f)

    poses = pose_data['poses']

    # Extract features
    features = extractor.extract_sequence_features(poses, is_right_handed)

    # Save if requested
    if save_path and features:
        extractor.save_features(features, save_path)

    return features


# Example usage
if __name__ == "__main__":
    """
    Test the feature extractor.
    """
    print("=" * 60)
    print("Baseball Pitching Feature Extractor - Test Mode")
    print("=" * 60)

    extractor = PitchingFeatureExtractor()

    print("\nFeatures extracted for each pitch:")
    print("-" * 60)
    print("1. Arm Slot & Angles:")
    print("   - Elbow angle at release")
    print("   - Arm slot height")
    print("   - Arm extension")
    print("\n2. Hip-Shoulder Separation:")
    print("   - Maximum separation angle")
    print("   - Average separation")
    print("\n3. Stride Mechanics:")
    print("   - Stride length (normalized)")
    print("   - Stride direction")
    print("   - Knee flexion")
    print("\n4. Release Point:")
    print("   - Release height")
    print("   - Forward extension")
    print("   - Lateral position")
    print("\n5. Tempo/Timing:")
    print("   - Total delivery time")
    print("   - Release timing")

    # Example usage
    # features = extract_pitching_features(
    #     "data/pose_data/sample_pose.json",
    #     is_right_handed=True,
    #     save_path="data/pose_data/sample_features.json"
    # )
    # print(f"\nExtracted features: {features}")

    print("\nTo test, uncomment the example code and provide a pose JSON file.")
