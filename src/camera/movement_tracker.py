
"""Track hand position and velocity from hand landmarks."""

import math

class MovementTracker:
    """Calculate hand position and velocity."""

    def __init__(self):
        self.previous_position = None
        self.previous_timestamp = None

    def reset(self):
        """Reset tracking when no hand is detected."""
        self.previous_position = None
        self.previous_timestamp = None

    def update(self, hand_landmarks, timestamp):
        """
        Update movement measurements.

        Args:
            hand_landmarks: MediaPipe landmarks for one hand, or None.
            timestamp: Current timestamp in seconds.

        Returns:
            Dictionary containing hand position and velocity.
        """

        # No hand detected
        if hand_landmarks is None:
            self.reset()

            return {
                "timestamp": timestamp,
                "hand_detected": False,
                "hand_x": None,
                "hand_y": None,
                "velocity": None,
            }

        # Calculate the centre of the hand using all 21 landmarks
        hand_x = sum(point.x for point in hand_landmarks) / len(hand_landmarks)
        hand_y = sum(point.y for point in hand_landmarks) / len(hand_landmarks)

        velocity = None

        # Calculate velocity from the previous position
        if self.previous_position is not None:
            previous_x, previous_y = self.previous_position
            delta_time = timestamp - self.previous_timestamp

            if 0 < delta_time <= 0.5:
                distance = math.sqrt(
                    (hand_x - previous_x) ** 2
                    + (hand_y - previous_y) ** 2
                )

                velocity = distance / delta_time

        # Store current position and timestamp
        self.previous_position = (hand_x, hand_y)
        self.previous_timestamp = timestamp

        return {
            "timestamp": timestamp,
            "hand_detected": True,
            "hand_x": hand_x,
            "hand_y": hand_y,
            "velocity": velocity,
        }
