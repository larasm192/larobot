import unittest

from src.camera.presence import PerformerPresenceTracker


class PerformerPresenceTrackerTests(unittest.TestCase):
    def test_brief_face_detection_does_not_trigger_arrival(self):
        tracker = PerformerPresenceTracker()

        self.assertEqual(tracker.update(True, 0.0), (False, False))
        self.assertEqual(tracker.update(True, 0.3), (False, False))
        self.assertEqual(tracker.update(False, 0.4), (False, False))
        self.assertEqual(tracker.update(False, 3.0), (False, False))

    def test_continuous_presence_triggers_once(self):
        tracker = PerformerPresenceTracker()

        self.assertEqual(tracker.update(True, 1.0), (False, False))
        self.assertEqual(tracker.update(True, 1.25), (False, False))
        self.assertEqual(tracker.update(True, 1.5), (True, True))
        self.assertEqual(tracker.update(True, 2.0), (True, False))
        self.assertEqual(tracker.update(True, 3.0), (True, False))

    def test_brief_detection_failure_does_not_register_departure(self):
        tracker = PerformerPresenceTracker()
        tracker.update(True, 0.0)
        self.assertEqual(tracker.update(True, 0.5), (True, True))

        self.assertEqual(tracker.update(False, 1.0), (True, False))
        self.assertEqual(tracker.update(True, 2.9), (True, False))
        self.assertEqual(tracker.update(False, 3.0), (True, False))
        self.assertEqual(tracker.update(False, 4.99), (True, False))
        self.assertEqual(tracker.update(False, 5.0), (False, False))

    def test_return_after_confirmed_departure_triggers_new_arrival(self):
        tracker = PerformerPresenceTracker()
        tracker.update(True, 0.0)
        tracker.update(True, 0.5)
        tracker.update(False, 1.0)
        self.assertEqual(tracker.update(False, 3.0), (False, False))

        self.assertEqual(tracker.update(True, 3.1), (False, False))
        self.assertEqual(tracker.update(True, 3.6), (True, True))


if __name__ == "__main__":
    unittest.main()
