"""
Pose Estimation Module using MediaPipe

This module extracts human body keypoints from baseball pitching videos.
It uses Google's MediaPipe Pose model to detect 33 body landmarks in 3D space.

Learning Notes:
- MediaPipe Pose detects 33 landmarks (joints) on the human body
- Each landmark has x, y, z coordinates (z is depth) and visibility score
- This converts video pixels into structured numerical data
- The pose data can then be used to calculate angles, distances, and movements

MediaPipe Landmarks (key ones for pitching):
- 11, 12: Shoulders (left, right)
- 13, 14: Elbows (left, right)
- 15, 16: Wrists (left, right)
- 23, 24: Hips (left, right)
- 25, 26: Knees (left, right)
- 27, 28: Ankles (left, right)
"""

import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PoseEstimator:
    """
    Extracts pose keypoints from baseball pitching videos using MediaPipe.

    This class:
    1. Processes video frames through MediaPipe Pose model
    2. Extracts 33 body landmarks per frame
    3. Saves pose sequences for analysis
    4. Provides visualization tools
    """

    def __init__(self, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 model_complexity: int = 1):
        """
        Initialize the pose estimator.

        Args:
            min_detection_confidence: Minimum confidence for pose detection (0-1)
            min_tracking_confidence: Minimum confidence for pose tracking (0-1)
            model_complexity: Model complexity (0=lite, 1=full, 2=heavy)
                             0: Fastest, least accurate
                             1: Good balance (recommended)
                             2: Most accurate, slowest

        Learning Note:
            Higher confidence = fewer false positives but might miss some poses
            Model complexity 1 is best for most use cases
        """
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,  # False for video processing (tracks across frames)
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        logger.info(f"PoseEstimator initialized (complexity={model_complexity})")

    def process_frame(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Process a single frame and extract pose landmarks.

        Args:
            frame: Input frame (BGR format from OpenCV)

        Returns:
            Dictionary containing:
                - landmarks: List of 33 landmarks, each with x, y, z, visibility
                - frame_shape: Original frame dimensions
            Returns None if no pose detected

        Example:
            >>> estimator = PoseEstimator()
            >>> result = estimator.process_frame(frame)
            >>> if result:
            ...     print(f"Detected {len(result['landmarks'])} landmarks")
        """
        # Convert BGR to RGB (MediaPipe uses RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame
        results = self.pose.process(frame_rgb)

        if not results.pose_landmarks:
            return None

        # Extract landmarks
        landmarks = []
        for landmark in results.pose_landmarks.landmark:
            landmarks.append({
                'x': landmark.x,  # Normalized to [0, 1] (0=left, 1=right)
                'y': landmark.y,  # Normalized to [0, 1] (0=top, 1=bottom)
                'z': landmark.z,  # Depth (relative to hips, can be negative)
                'visibility': landmark.visibility  # [0, 1] confidence score
            })

        return {
            'landmarks': landmarks,
            'frame_shape': frame.shape[:2]  # (height, width)
        }

    def process_video(self, video_path: str, save_path: Optional[str] = None) -> List[Dict]:
        """
        Process entire video and extract pose sequence.

        Args:
            video_path: Path to input video
            save_path: Optional path to save pose data as JSON

        Returns:
            List of pose dictionaries (one per frame)
            Each dict contains landmarks and metadata

        Example:
            >>> poses = estimator.process_video("pitch.mp4", "pitch_pose.json")
            >>> print(f"Extracted poses from {len(poses)} frames")
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        poses = []
        frame_count = 0

        logger.info(f"Processing video: {video_path}")

        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break

            # Process frame
            pose_data = self.process_frame(frame)

            if pose_data:
                pose_data['frame_number'] = frame_count
                poses.append(pose_data)
            else:
                # No pose detected in this frame
                logger.warning(f"No pose detected in frame {frame_count}")
                poses.append({
                    'frame_number': frame_count,
                    'landmarks': None,
                    'frame_shape': frame.shape[:2]
                })

            frame_count += 1

        cap.release()

        logger.info(f"Processed {frame_count} frames, detected poses in {sum(1 for p in poses if p.get('landmarks'))} frames")

        # Save if requested
        if save_path:
            self.save_poses(poses, save_path)

        return poses

    def save_poses(self, poses: List[Dict], save_path: str):
        """
        Save pose data to JSON file.

        Args:
            poses: List of pose dictionaries
            save_path: Output JSON file path
        """
        # Create directory if needed
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

        with open(save_path, 'w') as f:
            json.dump({
                'total_frames': len(poses),
                'detected_frames': sum(1 for p in poses if p.get('landmarks')),
                'poses': poses
            }, f, indent=2)

        logger.info(f"Saved pose data to {save_path}")

    def load_poses(self, json_path: str) -> List[Dict]:
        """
        Load pose data from JSON file.

        Args:
            json_path: Path to JSON file

        Returns:
            List of pose dictionaries
        """
        with open(json_path, 'r') as f:
            data = json.load(f)

        logger.info(f"Loaded {data['total_frames']} poses from {json_path}")
        return data['poses']

    def draw_pose_on_frame(self, frame: np.ndarray, landmarks: List[Dict]) -> np.ndarray:
        """
        Draw pose landmarks on a frame for visualization.

        Args:
            frame: Input frame (BGR)
            landmarks: List of landmark dictionaries

        Returns:
            Frame with pose drawn on it

        Example:
            >>> frame_with_pose = estimator.draw_pose_on_frame(frame, pose['landmarks'])
            >>> cv2.imshow('Pose', frame_with_pose)
        """
        # Convert landmarks back to MediaPipe format
        mp_landmarks = self.mp_pose.PoseLandmark

        # Create MediaPipe landmark list
        pose_landmarks = mp.solutions.pose.PoseLandmark

        # Draw on frame
        annotated_frame = frame.copy()

        h, w = frame.shape[:2]

        # Draw connections between landmarks
        connections = self.mp_pose.POSE_CONNECTIONS

        for connection in connections:
            start_idx = connection[0]
            end_idx = connection[1]

            if landmarks[start_idx]['visibility'] > 0.5 and landmarks[end_idx]['visibility'] > 0.5:
                start_point = (
                    int(landmarks[start_idx]['x'] * w),
                    int(landmarks[start_idx]['y'] * h)
                )
                end_point = (
                    int(landmarks[end_idx]['x'] * w),
                    int(landmarks[end_idx]['y'] * h)
                )

                cv2.line(annotated_frame, start_point, end_point, (0, 255, 0), 2)

        # Draw landmark points
        for landmark in landmarks:
            if landmark['visibility'] > 0.5:
                x = int(landmark['x'] * w)
                y = int(landmark['y'] * h)
                cv2.circle(annotated_frame, (x, y), 5, (0, 0, 255), -1)

        return annotated_frame

    def visualize_pose_sequence(self, video_path: str, poses: List[Dict],
                                output_path: Optional[str] = None):
        """
        Create video with pose overlay for visualization.

        Args:
            video_path: Original video path
            poses: List of pose dictionaries
            output_path: Optional path to save annotated video

        Example:
            >>> poses = estimator.process_video("pitch.mp4")
            >>> estimator.visualize_pose_sequence("pitch.mp4", poses, "pitch_annotated.mp4")
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Create video writer if output path provided
        out = None
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break

            # Draw pose if available
            if frame_idx < len(poses) and poses[frame_idx].get('landmarks'):
                annotated = self.draw_pose_on_frame(frame, poses[frame_idx]['landmarks'])
            else:
                annotated = frame

            # Write to output
            if out:
                out.write(annotated)

            # Optionally display (comment out for batch processing)
            # cv2.imshow('Pose Visualization', annotated)
            # if cv2.waitKey(1) & 0xFF == ord('q'):
            #     break

            frame_idx += 1

        cap.release()
        if out:
            out.release()
            logger.info(f"Saved annotated video to {output_path}")

        cv2.destroyAllWindows()

    def get_landmark_names(self) -> Dict[int, str]:
        """
        Get mapping of landmark indices to body part names.

        Returns:
            Dictionary mapping index to landmark name

        Example:
            >>> names = estimator.get_landmark_names()
            >>> print(names[11])  # 'LEFT_SHOULDER'
        """
        return {i: landmark.name for i, landmark in enumerate(self.mp_pose.PoseLandmark)}

    def close(self):
        """Release MediaPipe resources."""
        self.pose.close()


# Convenience functions
def extract_pose_from_video(video_path: str, save_json: bool = True) -> List[Dict]:
    """
    Simple function to extract pose from a video.

    Args:
        video_path: Path to video file
        save_json: Whether to save pose data as JSON

    Returns:
        List of pose dictionaries
    """
    estimator = PoseEstimator()

    # Generate output path
    video_name = Path(video_path).stem
    json_path = f"data/pose_data/{video_name}_pose.json" if save_json else None

    poses = estimator.process_video(video_path, json_path)
    estimator.close()

    return poses


# Example usage
if __name__ == "__main__":
    """
    Test the pose estimator.
    """
    print("=" * 60)
    print("Baseball Pitch Pose Estimator - Test Mode")
    print("=" * 60)

    estimator = PoseEstimator()

    # Print landmark names for reference
    print("\nMediaPipe Pose Landmarks:")
    print("-" * 60)
    names = estimator.get_landmark_names()

    print("\nKey landmarks for pitching analysis:")
    key_landmarks = {
        11: "LEFT_SHOULDER",
        12: "RIGHT_SHOULDER",
        13: "LEFT_ELBOW",
        14: "RIGHT_ELBOW",
        15: "LEFT_WRIST",
        16: "RIGHT_WRIST",
        23: "LEFT_HIP",
        24: "RIGHT_HIP",
        25: "LEFT_KNEE",
        26: "RIGHT_KNEE",
        27: "LEFT_ANKLE",
        28: "RIGHT_ANKLE"
    }

    for idx, name in key_landmarks.items():
        print(f"  {idx:2d}: {name}")

    # Example usage
    # video_path = "data/raw_videos/sample.mp4"
    # poses = estimator.process_video(video_path, "data/pose_data/sample_pose.json")
    # print(f"\nProcessed {len(poses)} frames")

    # # Create annotated video
    # estimator.visualize_pose_sequence(
    #     video_path,
    #     poses,
    #     "data/processed_videos/sample_annotated.mp4"
    # )

    estimator.close()

    print("\nTo test, uncomment the example code and provide a video file.")
    print("\nUsage:")
    print("  from src.pose_estimator import extract_pose_from_video")
    print("  poses = extract_pose_from_video('video.mp4')")
