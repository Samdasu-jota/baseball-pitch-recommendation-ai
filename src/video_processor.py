"""
Video Preprocessing Module

This module handles video preprocessing for baseball pitch analysis:
- Frame extraction from videos
- Video normalization (resolution, format)
- Frame rate standardization
- Video quality checks

Learning Notes:
- OpenCV (cv2) is the main library for video processing
- Videos are sequences of frames (images)
- We process videos into consistent format for pose estimation
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoProcessor:
    """
    Processes baseball pitching videos for pose estimation analysis.

    This class handles:
    - Loading videos
    - Extracting frames
    - Normalizing resolution and format
    - Quality validation
    """

    def __init__(self, target_width: int = 640, target_height: int = 480, target_fps: int = 30):
        """
        Initialize the video processor.

        Args:
            target_width: Standard width for all processed videos
            target_height: Standard height for all processed videos
            target_fps: Target frames per second (for consistency)

        Note:
            640x480 is a good balance between quality and processing speed.
            Higher resolution = more accurate pose estimation but slower processing.
        """
        self.target_width = target_width
        self.target_height = target_height
        self.target_fps = target_fps

        logger.info(f"VideoProcessor initialized: {target_width}x{target_height} @ {target_fps}fps")

    def load_video(self, video_path: str) -> cv2.VideoCapture:
        """
        Load a video file.

        Args:
            video_path: Path to video file

        Returns:
            OpenCV VideoCapture object

        Raises:
            FileNotFoundError: If video file doesn't exist
            ValueError: If video cannot be opened
        """
        path = Path(video_path)

        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        logger.info(f"Video loaded: {video_path}")
        return cap

    def get_video_info(self, video_path: str) -> Dict:
        """
        Get information about a video file.

        Args:
            video_path: Path to video file

        Returns:
            Dictionary containing:
                - width: Video width in pixels
                - height: Video height in pixels
                - fps: Frames per second
                - frame_count: Total number of frames
                - duration: Duration in seconds

        Example:
            >>> processor = VideoProcessor()
            >>> info = processor.get_video_info("data/raw_videos/video.mp4")
            >>> print(f"Duration: {info['duration']:.2f}s")
        """
        cap = self.load_video(video_path)

        info = {
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }

        info['duration'] = info['frame_count'] / info['fps'] if info['fps'] > 0 else 0

        cap.release()

        logger.info(f"Video info: {info['width']}x{info['height']}, {info['fps']:.2f}fps, {info['duration']:.2f}s")
        return info

    def extract_frames(self, video_path: str, max_frames: Optional[int] = None) -> List[np.ndarray]:
        """
        Extract all frames from a video.

        Args:
            video_path: Path to video file
            max_frames: Optional limit on number of frames to extract

        Returns:
            List of frames as numpy arrays (BGR format)

        Example:
            >>> frames = processor.extract_frames("video.mp4")
            >>> print(f"Extracted {len(frames)} frames")
            >>> print(f"First frame shape: {frames[0].shape}")  # (height, width, 3)
        """
        cap = self.load_video(video_path)
        frames = []

        frame_count = 0
        while True:
            ret, frame = cap.read()

            if not ret:
                break  # End of video

            frames.append(frame)
            frame_count += 1

            if max_frames and frame_count >= max_frames:
                break

        cap.release()

        logger.info(f"Extracted {len(frames)} frames from {video_path}")
        return frames

    def resize_frame(self, frame: np.ndarray, width: Optional[int] = None,
                    height: Optional[int] = None, maintain_aspect_ratio: bool = True) -> np.ndarray:
        """
        Resize a single frame.

        Args:
            frame: Input frame (numpy array)
            width: Target width (None to use default)
            height: Target height (None to use default)
            maintain_aspect_ratio: If True, maintains aspect ratio with padding

        Returns:
            Resized frame

        Learning Note:
            cv2.resize() uses interpolation to resize images.
            INTER_AREA is best for shrinking, INTER_CUBIC for enlarging.
        """
        target_w = width or self.target_width
        target_h = height or self.target_height

        if not maintain_aspect_ratio:
            # Simple resize (may distort image)
            return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

        # Maintain aspect ratio with letterboxing (black bars)
        h, w = frame.shape[:2]
        aspect = w / h
        target_aspect = target_w / target_h

        if aspect > target_aspect:
            # Width is limiting factor
            new_w = target_w
            new_h = int(target_w / aspect)
        else:
            # Height is limiting factor
            new_h = target_h
            new_w = int(target_h * aspect)

        # Resize frame
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Create black canvas
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)

        # Center the resized frame on canvas
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2

        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

        return canvas

    def normalize_video(self, video_path: str, output_path: str,
                       target_fps: Optional[int] = None) -> Dict:
        """
        Normalize a video to standard format.

        This function:
        1. Resizes all frames to target resolution
        2. Adjusts frame rate if needed
        3. Saves as standardized MP4

        Args:
            video_path: Input video path
            output_path: Output video path
            target_fps: Target FPS (None to use default)

        Returns:
            Dictionary with processing info

        Example:
            >>> result = processor.normalize_video(
            ...     "raw_videos/pitch.mp4",
            ...     "processed_videos/pitch_normalized.mp4"
            ... )
        """
        cap = self.load_video(video_path)

        # Get original video info
        orig_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = target_fps or self.target_fps

        # Create output directory if needed
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # Define video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # MP4 codec
        out = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (self.target_width, self.target_height)
        )

        frame_count = 0
        processed_count = 0

        # Calculate frame skip for FPS adjustment
        # If original is 60fps and target is 30fps, skip every other frame
        frame_skip = max(1, int(orig_fps / fps)) if orig_fps > fps else 1

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # Skip frames if needed to adjust FPS
            if frame_count % frame_skip == 0:
                # Resize frame
                normalized_frame = self.resize_frame(frame)
                out.write(normalized_frame)
                processed_count += 1

            frame_count += 1

        cap.release()
        out.release()

        result = {
            'input_path': video_path,
            'output_path': output_path,
            'original_frames': frame_count,
            'processed_frames': processed_count,
            'original_fps': orig_fps,
            'target_fps': fps,
            'resolution': f"{self.target_width}x{self.target_height}"
        }

        logger.info(f"Video normalized: {frame_count} -> {processed_count} frames")
        return result

    def validate_video_quality(self, video_path: str) -> Dict:
        """
        Check if video meets minimum quality requirements for pose estimation.

        Args:
            video_path: Path to video file

        Returns:
            Dictionary with validation results:
                - is_valid: Boolean indicating if video passes all checks
                - issues: List of any quality issues found
                - recommendations: Suggestions for improvement

        Quality checks:
        - Resolution (minimum 360p)
        - Duration (at least 2 seconds, max 60 seconds)
        - Frame rate (at least 15 fps)
        - Readability (no corrupted frames)
        """
        issues = []
        recommendations = []

        try:
            info = self.get_video_info(video_path)

            # Check resolution
            if info['height'] < 360:
                issues.append(f"Low resolution: {info['height']}p (minimum 360p recommended)")
                recommendations.append("Use a higher quality video source")

            # Check duration
            if info['duration'] < 2:
                issues.append(f"Video too short: {info['duration']:.1f}s (minimum 2s)")
                recommendations.append("Ensure video captures complete pitch delivery")

            if info['duration'] > 60:
                issues.append(f"Video too long: {info['duration']:.1f}s (trim to pitch delivery)")
                recommendations.append("Trim video to show only the pitch motion")

            # Check frame rate
            if info['fps'] < 15:
                issues.append(f"Low frame rate: {info['fps']:.1f}fps (minimum 15fps)")
                recommendations.append("Use video recorded at higher frame rate")

            # Try to read first and last frames
            cap = self.load_video(video_path)
            ret, _ = cap.read()
            if not ret:
                issues.append("Cannot read video frames")
                recommendations.append("Video file may be corrupted")

            cap.release()

            is_valid = len(issues) == 0

            return {
                'is_valid': is_valid,
                'issues': issues,
                'recommendations': recommendations,
                'video_info': info
            }

        except Exception as e:
            return {
                'is_valid': False,
                'issues': [f"Error validating video: {str(e)}"],
                'recommendations': ["Ensure video file is not corrupted"],
                'video_info': None
            }


# Convenience functions
def extract_frames_from_video(video_path: str) -> List[np.ndarray]:
    """
    Simple function to extract all frames from a video.

    Args:
        video_path: Path to video file

    Returns:
        List of frames as numpy arrays
    """
    processor = VideoProcessor()
    return processor.extract_frames(video_path)


def normalize_pitching_video(input_path: str, output_path: str) -> str:
    """
    Normalize a pitching video to standard format.

    Args:
        input_path: Input video path
        output_path: Output video path

    Returns:
        Path to normalized video
    """
    processor = VideoProcessor()
    result = processor.normalize_video(input_path, output_path)
    return result['output_path']


# Example usage
if __name__ == "__main__":
    """
    Test the video processor.
    """
    print("=" * 60)
    print("Baseball Pitch Video Processor - Test Mode")
    print("=" * 60)

    processor = VideoProcessor()

    # Example: Get video info
    # video_path = "data/raw_videos/sample.mp4"
    # info = processor.get_video_info(video_path)
    # print(f"\nVideo Info: {info}")

    # Example: Validate video quality
    # validation = processor.validate_video_quality(video_path)
    # print(f"\nValidation: {validation}")

    # Example: Extract frames
    # frames = processor.extract_frames(video_path, max_frames=10)
    # print(f"\nExtracted {len(frames)} frames")

    # Example: Normalize video
    # result = processor.normalize_video(
    #     "data/raw_videos/sample.mp4",
    #     "data/processed_videos/sample_normalized.mp4"
    # )
    # print(f"\nNormalized video: {result}")

    print("\nTo test, uncomment the example code and provide a video file.")
    print("\nUsage:")
    print("  from src.video_processor import VideoProcessor")
    print("  processor = VideoProcessor()")
    print("  frames = processor.extract_frames('video.mp4')")
