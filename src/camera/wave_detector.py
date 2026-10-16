
"""Detect waving motions from hand landmark positions."""

from collections import deque


class WaveDetector:
    """Recognise horizontal, vertical, or diagonal waving."""

    def __init__(self):
        self.positions = deque()
        self.last_wave_time = 0.0
        self.last_movement_time = 0.0
        self.is_waving = False

    def update(self, x, y, timestamp):
        """Return True while a recognised wave is active."""
        self.positions.append((timestamp, x, y))

        # Keep only the most recent 1.5 seconds
        while (
            self.positions
            and timestamp - self.positions[0][0] > 1.5
        ):
            self.positions.popleft()

        points = list(self.positions)

        if len(points) < 5:
            if (
                self.is_waving
                and timestamp - self.last_movement_time >= 0.6
            ):
                self.is_waving = False

            return self.is_waving

        # Choose the axis with the greatest range of movement
        x_values = [point[1] for point in points]
        y_values = [point[2] for point in points]

        x_range = max(x_values) - min(x_values)
        y_range = max(y_values) - min(y_values)

        axis = 1 if x_range >= y_range else 2

        min_movement = 0.035
        directions = []
        previous_position = points[0][axis]

        for point in points[1:]:
            current_position = point[axis]
            difference = current_position - previous_position

            if abs(difference) >= min_movement:
                direction = 1 if difference > 0 else -1

                if not directions or direction != directions[-1]:
                    directions.append(direction)

                previous_position = current_position
                self.last_movement_time = timestamp

        # Recognise repeated changes of direction
        if (
            len(directions) >= 4
            and timestamp - self.last_wave_time >= 2.0
        ):
            self.is_waving = True
            self.last_wave_time = timestamp

        # Keep waving active until movement stops
        if (
            self.is_waving
            and timestamp - self.last_movement_time >= 0.6
        ):
            self.is_waving = False

        return self.is_waving
