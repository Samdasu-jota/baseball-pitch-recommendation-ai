"""
Baseball Pitch Recommendation Engine

This module compares user pitching mechanics to professional pitchers
and recommends the top 3 most similar matches with detailed coaching insights.

Learning Notes:
- Uses similarity metrics (cosine similarity, Euclidean distance) to compare features
- Generates explanations based on which features are similar
- Provides actionable coaching cues for improvement
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import euclidean
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PitchingRecommender:
    """
    Recommends professional pitchers based on similarity to user's mechanics.

    This class:
    1. Compares user features to pro pitcher database
    2. Calculates similarity scores
    3. Ranks and selects top 3 matches
    4. Generates detailed explanations and coaching cues
    """

    def __init__(self, similarity_metric: str = "cosine"):
        """
        Initialize the recommender.

        Args:
            similarity_metric: "cosine" or "euclidean"
                - Cosine: Measures angle between feature vectors (0-1, higher=more similar)
                - Euclidean: Measures straight-line distance (lower=more similar)

        Learning Note:
            Cosine similarity is better when we care about the "shape" of mechanics
            regardless of absolute magnitudes. Euclidean is better for exact matches.
        """
        self.similarity_metric = similarity_metric
        logger.info(f"PitchingRecommender initialized (metric={similarity_metric})")

    def normalize_features(self, features: Dict) -> np.ndarray:
        """
        Convert feature dictionary to normalized numpy array.

        Args:
            features: Dictionary of pitching features

        Returns:
            Normalized feature vector

        Learning Note:
            Normalization ensures all features contribute equally to similarity.
            Without it, features with large magnitudes would dominate.
        """
        # Define feature order (must be consistent across all comparisons)
        feature_keys = [
            'release_elbow_angle',
            'release_arm_slot_height',
            'release_extension',
            'release_height',
            'max_elbow_angle',
            'max_hip_shoulder_separation',
            'stride_length',
            'stride_angle',
            'knee_flexion',
            'tempo',
            'avg_hip_shoulder_separation',
            'avg_arm_slot_height',
            'normalized_stride',
            'normalized_release_height',
        ]

        # Extract values in consistent order
        values = []
        for key in feature_keys:
            if key in features:
                values.append(features[key])
            else:
                values.append(0.0)  # Default if missing

        # Convert to numpy array and normalize
        vector = np.array(values)

        # Z-score normalization: (x - mean) / std
        # For single vector, we'll use min-max normalization instead
        # This scales each feature to [0, 1] range
        vector_min = vector.min()
        vector_max = vector.max()

        if vector_max - vector_min > 0:
            normalized = (vector - vector_min) / (vector_max - vector_min)
        else:
            normalized = vector

        return normalized

    def calculate_similarity(self, user_features: np.ndarray,
                            pro_features: np.ndarray) -> float:
        """
        Calculate similarity between user and pro features.

        Args:
            user_features: User feature vector
            pro_features: Pro pitcher feature vector

        Returns:
            Similarity score (higher = more similar for cosine, lower = more similar for euclidean)

        Learning Note:
            Cosine similarity: Computes cos(angle) between vectors
            - 1.0 = identical direction
            - 0.0 = perpendicular (completely different)
            - -1.0 = opposite direction
        """
        if self.similarity_metric == "cosine":
            # Reshape for sklearn (expects 2D arrays)
            similarity = cosine_similarity(
                user_features.reshape(1, -1),
                pro_features.reshape(1, -1)
            )[0][0]
            return similarity

        elif self.similarity_metric == "euclidean":
            # Lower distance = more similar
            # Convert to similarity score (invert)
            distance = euclidean(user_features, pro_features)
            # Convert distance to similarity (0-1 scale, higher=more similar)
            similarity = 1 / (1 + distance)
            return similarity

        else:
            raise ValueError(f"Unknown metric: {self.similarity_metric}")

    def explain_similarity(self, user_features: Dict, pro_features: Dict,
                          pro_name: str, pro_throws: str) -> Dict:
        """
        Generate detailed explanation of why these pitchers are similar.

        Args:
            user_features: User's pitching features
            pro_features: Pro pitcher's features
            pro_name: Pro pitcher's name
            pro_throws: Pro pitcher's handedness

        Returns:
            Dictionary with:
                - similar_mechanics: List of mechanics that are similar
                - coaching_cues: List of specific things to study
                - notable_differences: List of key differences
        """
        similar_mechanics = []
        coaching_cues = []
        notable_differences = []

        # Define thresholds for "similar" (within 10% for normalized features)
        SIMILARITY_THRESHOLD = 0.1

        # Compare arm slot
        user_arm_slot = user_features.get('release_arm_slot_height', 0)
        pro_arm_slot = pro_features.get('release_arm_slot_height', 0)

        if abs(user_arm_slot - pro_arm_slot) < SIMILARITY_THRESHOLD:
            similar_mechanics.append("Arm slot angle")
            coaching_cues.append(
                f"Study {pro_name}'s arm path from leg lift through release - "
                f"your arm slot height is very similar"
            )
        else:
            diff = "higher" if user_arm_slot < pro_arm_slot else "lower"
            notable_differences.append(
                f"Your arm slot is {diff} than {pro_name}'s - "
                f"focus on shoulder mobility to adjust if needed"
            )

        # Compare hip-shoulder separation
        user_separation = user_features.get('max_hip_shoulder_separation', 0)
        pro_separation = pro_features.get('max_hip_shoulder_separation', 0)

        if abs(user_separation - pro_separation) < 15:  # Within 15 degrees
            similar_mechanics.append("Hip-shoulder separation")
            coaching_cues.append(
                f"Watch how {pro_name} sequences hip rotation before shoulder rotation - "
                f"this generates power similar to your mechanics"
            )
        else:
            if user_separation < pro_separation:
                coaching_cues.append(
                    f"{pro_name} achieves greater hip-shoulder separation ({pro_separation:.1f}° vs your {user_separation:.1f}°) - "
                    f"work on delaying shoulder rotation after hip opening"
                )

        # Compare stride length
        user_stride = user_features.get('normalized_stride', 0)
        pro_stride = pro_features.get('normalized_stride', 0)

        if abs(user_stride - pro_stride) < 0.15:
            similar_mechanics.append("Stride length")
            coaching_cues.append(
                f"Your stride length matches {pro_name}'s well - "
                f"observe their balance and direction toward home plate"
            )
        else:
            diff = "shorter" if user_stride < pro_stride else "longer"
            notable_differences.append(
                f"Your stride is {diff} than {pro_name}'s - "
                f"this affects timing and leverage differently"
            )

        # Compare release point
        user_release = user_features.get('normalized_release_height', 0)
        pro_release = pro_features.get('normalized_release_height', 0)

        if abs(user_release - pro_release) < 0.1:
            similar_mechanics.append("Release point height")
            coaching_cues.append(
                f"Pay attention to {pro_name}'s front leg extension at release - "
                f"your release points are at similar heights"
            )

        # Compare tempo
        user_tempo = user_features.get('tempo', 0)
        pro_tempo = pro_features.get('tempo', 0)

        if abs(user_tempo - pro_tempo) < 0.15:
            similar_mechanics.append("Delivery tempo")
            coaching_cues.append(
                f"{pro_name}'s delivery rhythm is similar to yours - "
                f"note their timing from leg lift to release"
            )
        else:
            diff = "slower" if user_tempo < pro_tempo else "faster"
            notable_differences.append(
                f"Your delivery tempo is {diff} than {pro_name}'s - "
                f"tempo affects both deception and command"
            )

        # General coaching summary
        if len(similar_mechanics) >= 3:
            summary = (
                f"{pro_name} is an excellent match for your mechanics, "
                f"particularly in {', '.join(similar_mechanics[:2])}"
            )
        else:
            summary = (
                f"While {pro_name}'s mechanics differ in some ways, "
                f"studying their {similar_mechanics[0] if similar_mechanics else 'delivery'} "
                f"can provide valuable insights"
            )

        return {
            'summary': summary,
            'similar_mechanics': similar_mechanics,
            'coaching_cues': coaching_cues[:3],  # Top 3 most important
            'notable_differences': notable_differences,
            'handedness_note': f"{pro_name} throws {pro_throws}-handed" if pro_throws else None
        }

    def recommend(self, user_features: Dict, pro_database: List[Dict],
                 top_k: int = 3) -> List[Dict]:
        """
        Recommend top K most similar professional pitchers.

        Args:
            user_features: User's pitching features
            pro_database: List of pro pitcher feature dictionaries
            top_k: Number of recommendations (default 3)

        Returns:
            List of recommendation dictionaries with:
                - rank: 1, 2, or 3
                - pitcher_name: Pro pitcher's name
                - similarity_score: Similarity score (0-1, higher=more similar)
                - explanation: Detailed explanation of similarity
                - video_url: URL to pro pitcher's video

        Example:
            >>> recommender = PitchingRecommender()
            >>> recommendations = recommender.recommend(user_features, pro_database)
            >>> for rec in recommendations:
            ...     print(f"{rec['rank']}. {rec['pitcher_name']} ({rec['similarity_score']:.2%})")
        """
        if not pro_database:
            logger.error("Pro database is empty")
            return []

        # Normalize user features
        user_vector = self.normalize_features(user_features)

        # Calculate similarity with each pro pitcher
        similarities = []

        for pro in pro_database:
            pro_vector = self.normalize_features(pro['features'])

            similarity_score = self.calculate_similarity(user_vector, pro_vector)

            similarities.append({
                'pitcher_id': pro['id'],
                'pitcher_name': pro['name'],
                'pitcher_throws': pro.get('throws', 'right'),
                'similarity_score': similarity_score,
                'features': pro['features'],
                'metadata': pro.get('metadata', {})
            })

        # Sort by similarity (descending for cosine, ascending for euclidean)
        similarities.sort(key=lambda x: x['similarity_score'], reverse=True)

        # Get top K
        top_matches = similarities[:top_k]

        # Generate explanations
        recommendations = []

        for rank, match in enumerate(top_matches, 1):
            explanation = self.explain_similarity(
                user_features,
                match['features'],
                match['pitcher_name'],
                match['pitcher_throws']
            )

            recommendation = {
                'rank': rank,
                'pitcher_name': match['pitcher_name'],
                'throws': match['pitcher_throws'],
                'similarity_score': match['similarity_score'],
                'summary': explanation['summary'],
                'similar_mechanics': explanation['similar_mechanics'],
                'coaching_cues': explanation['coaching_cues'],
                'notable_differences': explanation['notable_differences'],
                'metadata': match['metadata']
            }

            recommendations.append(recommendation)

        logger.info(f"Generated {len(recommendations)} recommendations")

        return recommendations

    def format_recommendation_text(self, recommendations: List[Dict]) -> str:
        """
        Format recommendations as readable text.

        Args:
            recommendations: List of recommendation dictionaries

        Returns:
            Formatted text output
        """
        output = []
        output.append("=" * 70)
        output.append("TOP 3 RECOMMENDED PROFESSIONAL PITCHERS")
        output.append("=" * 70)

        for rec in recommendations:
            output.append(f"\n#{rec['rank']} - {rec['pitcher_name'].upper()} ({rec['throws']}-handed)")
            output.append(f"Similarity Score: {rec['similarity_score']:.1%}")
            output.append(f"\n{rec['summary']}")

            if rec['similar_mechanics']:
                output.append(f"\nSimilar Mechanics:")
                for mechanic in rec['similar_mechanics']:
                    output.append(f"  • {mechanic}")

            if rec['coaching_cues']:
                output.append(f"\nKey Coaching Cues:")
                for i, cue in enumerate(rec['coaching_cues'], 1):
                    output.append(f"  {i}. {cue}")

            if rec['notable_differences']:
                output.append(f"\nNotable Differences to Consider:")
                for diff in rec['notable_differences']:
                    output.append(f"  ⚠ {diff}")

            output.append("\n" + "-" * 70)

        output.append("\n💡 Practice Plan:")
        output.append("1. Watch each pitcher's video focusing on the similar mechanics")
        output.append("2. Film yourself and compare side-by-side")
        output.append("3. Work on one coaching cue at a time")
        output.append("4. Be mindful of the notable differences - adapt, don't copy exactly")

        return "\n".join(output)


# Convenience function
def get_recommendations(user_features: Dict, pro_database: List[Dict],
                       top_k: int = 3, similarity_metric: str = "cosine") -> List[Dict]:
    """
    Simple function to get recommendations.

    Args:
        user_features: User's pitching features
        pro_database: Pro pitcher database
        top_k: Number of recommendations
        similarity_metric: "cosine" or "euclidean"

    Returns:
        List of recommendation dictionaries
    """
    recommender = PitchingRecommender(similarity_metric=similarity_metric)
    return recommender.recommend(user_features, pro_database, top_k)


# Example usage
if __name__ == "__main__":
    """
    Test the recommendation engine.
    """
    print("=" * 70)
    print("Baseball Pitching Recommendation Engine - Test Mode")
    print("=" * 70)

    print("\nThis module compares user pitching mechanics to professional pitchers.")
    print("\nFeatures compared:")
    print("  1. Arm slot and elbow angles")
    print("  2. Hip-shoulder separation (power generation)")
    print("  3. Stride length and direction")
    print("  4. Release point height and extension")
    print("  5. Delivery tempo and timing")

    print("\nSimilarity Metrics:")
    print("  • Cosine Similarity: Measures angle between feature vectors")
    print("    - Range: 0-1 (1 = most similar)")
    print("    - Best for: Comparing overall mechanics 'shape'")
    print("\n  • Euclidean Distance: Measures straight-line distance")
    print("    - Converted to 0-1 similarity (1 = most similar)")
    print("    - Best for: Finding exact matches")

    print("\nTo use:")
    print("  from src.recommender import get_recommendations")
    print("  from src.database_builder import PitcherDatabase")
    print("")
    print("  # Load database")
    print("  db = PitcherDatabase()")
    print("  pro_database = db.get_all_features()")
    print("")
    print("  # Get recommendations")
    print("  recommendations = get_recommendations(user_features, pro_database)")
    print("")
    print("  # Print results")
    print("  for rec in recommendations:")
    print("      print(f\"{rec['rank']}. {rec['pitcher_name']}\")")
