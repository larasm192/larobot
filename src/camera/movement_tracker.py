
"""Track hand position and movement intensity from hand landmarks."""

from collections import deque
import math

class MovementTracker:
    """Calculate hand position, velocity and movement intensity."""

    def __init__(self, window_seconds=1.0):
        self.window_seconds = window_seconds
        self.positions = deque()
        self.previous_position = None
        self.previous_timestamp = None

    def reset(self):
        """Reset tracking when no hand is detected."""
        self.positions.clear()
        self.previous_position = None
        self.previous_timestamp = None

    def update(self, hand_landmarks, timestamp):
        """
        Update movement measurements.

        Args:
            hand_landmarks: MediaPipe landmarks for one hand, or None.
            timestamp: Current timestamp in seconds.

        Returns:
            Dictionary containing hand position, velocity and
            movement intensity.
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
                "movement_intensity": None,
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

        # Store valid velocity measurements
        if velocity is not None:
            self.positions.append((timestamp, velocity))

        # Keep only measurements within the rolling time window
        while (
            self.positions
            and timestamp - self.positions[0][0] > self.window_seconds
        ):
            self.positions.popleft()

        # Calculate average velocity over the window
        if self.positions:
            movement_intensity = sum(
                speed for _, speed in self.positions
            ) / len(self.positions)
        else:
            movement_intensity = 0.0

        return {
            "timestamp": timestamp,
            "hand_detected": True,
            "hand_x": hand_x,
            "hand_y": hand_y,
            "velocity": velocity,
            "movement_intensity": movement_intensity,
        }
