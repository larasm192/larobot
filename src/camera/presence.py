"""Temporal filtering for performer presence from face detections."""


PERFORMER_ARRIVAL_CONFIRM_SECONDS = 0.5
PERFORMER_DEPARTURE_CONFIRM_SECONDS = 2.0


class PerformerPresenceTracker:
    """Confirm performer arrivals and departures from raw face detections."""

    def __init__(self):
        self.person_present = False
        self._candidate_since = None

    def update(self, face_detected, timestamp):
        """Return (confirmed presence, arrival event) for a monotonic sample."""

        if face_detected == self.person_present:
            self._candidate_since = None
            return self.person_present, False

        if self._candidate_since is None:
            self._candidate_since = timestamp
            return self.person_present, False

        required_duration = (
            PERFORMER_ARRIVAL_CONFIRM_SECONDS
            if face_detected
            else PERFORMER_DEPARTURE_CONFIRM_SECONDS
        )
        if timestamp - self._candidate_since < required_duration:
            return self.person_present, False

        self.person_present = face_detected
        self._candidate_since = None
        return self.person_present, face_detected
