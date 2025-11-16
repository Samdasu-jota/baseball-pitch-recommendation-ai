"""
YouTube Video Downloader Module

This module handles downloading baseball pitching videos from YouTube using yt-dlp.
It provides functions to download videos in a standardized format for pose estimation.

Learning Notes:
- yt-dlp is a command-line tool wrapped in Python
- We download only video (no audio) to save space
- Videos are saved in MP4 format at consistent quality
"""

import os
import yt_dlp
from pathlib import Path
from typing import Optional, Dict
import logging

# Set up logging for debugging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoDownloader:
    """
    Downloads YouTube videos for baseball pitch analysis.

    Attributes:
        output_dir (Path): Directory where videos will be saved
        video_format (str): Preferred video format (default: mp4)
        max_resolution (str): Maximum video resolution (default: 720p)
    """

    def __init__(self, output_dir: str = "data/raw_videos", max_resolution: str = "720"):
        """
        Initialize the video downloader.

        Args:
            output_dir: Directory to save downloaded videos
            max_resolution: Maximum height in pixels (720, 1080, etc.)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_resolution = max_resolution

        logger.info(f"VideoDownloader initialized. Output directory: {self.output_dir}")

    def download(self, url: str, filename: Optional[str] = None) -> Dict[str, str]:
        """
        Download a video from YouTube.

        Args:
            url: YouTube video URL
            filename: Optional custom filename (without extension)
                     If None, uses video ID as filename

        Returns:
            Dictionary with:
                - 'status': 'success' or 'error'
                - 'filepath': Path to downloaded video (if successful)
                - 'message': Status message
                - 'metadata': Video metadata (title, duration, etc.)

        Example:
            >>> downloader = VideoDownloader()
            >>> result = downloader.download("https://youtube.com/watch?v=VIDEO_ID")
            >>> print(result['filepath'])
        """

        try:
            # Configure yt-dlp options
            ydl_opts = {
                'format': f'bestvideo[height<={self.max_resolution}][ext=mp4]/best[height<={self.max_resolution}]',
                'outtmpl': str(self.output_dir / (filename or '%(id)s.%(ext)s')),
                'quiet': False,  # Set to True to suppress output
                'no_warnings': False,
                # Download only video (no audio to save space)
                'postprocessors': [{
                    'key': 'FFmpegVideoConvertor',
                    'preferedformat': 'mp4',
                }],
                # Don't download playlist, only single video
                'noplaylist': True,
            }

            logger.info(f"Starting download from: {url}")

            # Download the video
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Extract video info first
                info = ydl.extract_info(url, download=False)

                # Create metadata
                metadata = {
                    'title': info.get('title', 'Unknown'),
                    'duration': info.get('duration', 0),
                    'uploader': info.get('uploader', 'Unknown'),
                    'upload_date': info.get('upload_date', 'Unknown'),
                    'resolution': f"{info.get('width', 0)}x{info.get('height', 0)}",
                    'video_id': info.get('id', 'Unknown'),
                }

                logger.info(f"Video info: {metadata['title']} ({metadata['duration']}s)")

                # Now download
                ydl.download([url])

                # Determine the actual filepath
                video_id = info.get('id', 'unknown')
                if filename:
                    filepath = self.output_dir / f"{filename}.mp4"
                else:
                    filepath = self.output_dir / f"{video_id}.mp4"

                logger.info(f"Download successful: {filepath}")

                return {
                    'status': 'success',
                    'filepath': str(filepath),
                    'message': f"Successfully downloaded: {metadata['title']}",
                    'metadata': metadata
                }

        except Exception as e:
            logger.error(f"Download failed: {str(e)}")
            return {
                'status': 'error',
                'filepath': None,
                'message': f"Download failed: {str(e)}",
                'metadata': None
            }

    def download_batch(self, urls: list, filenames: Optional[list] = None) -> list:
        """
        Download multiple videos.

        Args:
            urls: List of YouTube URLs
            filenames: Optional list of custom filenames (must match length of urls)

        Returns:
            List of result dictionaries (same format as download())

        Example:
            >>> urls = ["https://youtube.com/watch?v=ID1", "https://youtube.com/watch?v=ID2"]
            >>> results = downloader.download_batch(urls)
            >>> successful = [r for r in results if r['status'] == 'success']
        """

        if filenames and len(filenames) != len(urls):
            raise ValueError("Number of filenames must match number of URLs")

        results = []
        for i, url in enumerate(urls):
            filename = filenames[i] if filenames else None
            result = self.download(url, filename)
            results.append(result)

        # Summary
        successful = sum(1 for r in results if r['status'] == 'success')
        logger.info(f"Batch download complete: {successful}/{len(urls)} successful")

        return results

    def get_video_info(self, url: str) -> Dict:
        """
        Get video information without downloading.

        Args:
            url: YouTube video URL

        Returns:
            Dictionary with video metadata

        Example:
            >>> info = downloader.get_video_info("https://youtube.com/watch?v=VIDEO_ID")
            >>> print(f"Duration: {info['duration']}s")
        """

        try:
            ydl_opts = {'quiet': True}

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)

                return {
                    'title': info.get('title', 'Unknown'),
                    'duration': info.get('duration', 0),
                    'uploader': info.get('uploader', 'Unknown'),
                    'upload_date': info.get('upload_date', 'Unknown'),
                    'resolution': f"{info.get('width', 0)}x{info.get('height', 0)}",
                    'video_id': info.get('id', 'Unknown'),
                    'description': info.get('description', ''),
                }

        except Exception as e:
            logger.error(f"Failed to get video info: {str(e)}")
            return {'error': str(e)}


# Convenience function for simple usage
def download_video(url: str, output_dir: str = "data/raw_videos", filename: Optional[str] = None) -> str:
    """
    Simple function to download a single video.

    Args:
        url: YouTube video URL
        output_dir: Directory to save video
        filename: Optional custom filename

    Returns:
        Path to downloaded video file

    Example:
        >>> filepath = download_video("https://youtube.com/watch?v=VIDEO_ID")
        >>> print(f"Downloaded to: {filepath}")
    """
    downloader = VideoDownloader(output_dir)
    result = downloader.download(url, filename)

    if result['status'] == 'success':
        return result['filepath']
    else:
        raise Exception(result['message'])


# Example usage and testing
if __name__ == "__main__":
    """
    Test the video downloader with a sample video.
    Replace VIDEO_URL with an actual YouTube URL to test.
    """

    print("=" * 60)
    print("Baseball Pitch Video Downloader - Test Mode")
    print("=" * 60)

    # Initialize downloader
    downloader = VideoDownloader(output_dir="data/raw_videos")

    # Example: Get video info without downloading
    # test_url = "https://youtube.com/watch?v=SAMPLE_ID"
    # info = downloader.get_video_info(test_url)
    # print(f"\nVideo Info: {info}")

    # Example: Download a video
    # result = downloader.download(test_url, filename="test_pitch")
    # print(f"\nDownload Result: {result}")

    print("\nTo test, uncomment the example code and provide a YouTube URL.")
    print("\nUsage:")
    print("  from src.video_downloader import download_video")
    print("  filepath = download_video('YOUR_YOUTUBE_URL')")
