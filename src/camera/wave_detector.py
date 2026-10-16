"""Detect waving motions from hand landmark positions."""

from collections import deque


class WaveDetector:
    """Recognise repeated horizontal hand movements."""

    def __init__(self):
        self.positions = deque()
        self.last_wave_time = 0.0

    def update(self, x, timestamp):
        """Return True when a wave is detected."""
        self.positions.append((timestamp, x))

        # Keep only the most recent 1.5 seconds
        while (
            self.positions
            and timestamp - self.positions[0][0] > 1.5
        ):
            self.positions.popleft()

        if len(self.positions) < 5:
            return False

        directions = []
        previous_x = self.positions[0][1]
        min_movement = 0.035

        for _, current_x in list(self.positions)[1:]:
            difference = current_x - previous_x

            if abs(difference) >= min_movement:
                direction = 1 if difference > 0 else -1

                if not directions or direction != directions[-1]:
                    directions.append(direction)

                previous_x = current_x

        if (
            len(directions) >= 4
            and timestamp - self.last_wave_time >= 2.0
        ):
            self.last_wave_time = timestamp
            self.positions.clear()
            return True

        return False
