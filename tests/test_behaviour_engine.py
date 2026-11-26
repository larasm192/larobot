import unittest

from src.integration.behaviour_engine import BehaviourEngine
from src.integration.sensor_data import (
    AudioSensorData,
    SensorSnapshot,
    VisualSensorData,
)


def make_snapshot(
    emotion_timestamp=None,
    emotion=None,
    confidence=None,
    wave_detected=False,
):
    return SensorSnapshot(
        audio=AudioSensorData(
            emotion_timestamp=emotion_timestamp,
            lyric_emotion=emotion,
            lyric_emotion_confidence=confidence,
        ),
        visual=VisualSensorData(wave_detected=wave_detected),
    )


class BehaviourEngineTests(unittest.TestCase):
    def test_requires_confident_repeated_emotion_and_ignores_unknown_labels(self):
        engine = BehaviourEngine()

        self.assertEqual(
            engine.update(make_snapshot(1, "joy", 0.9)),
            [],
        )
        transitions = engine.update(make_snapshot(2, "joy", 0.9))
        self.assertEqual(len(transitions), 1)
        self.assertEqual(engine.get_state()["musical_response"], "happy")

        engine.update(make_snapshot(3, "sadness", 0.4))
        engine.update(make_snapshot(4, "sadness", 0.4))
        self.assertEqual(engine.get_state()["musical_response"], "happy")

        engine.update(make_snapshot(5, "unmapped", 0.95))
        engine.update(make_snapshot(6, "unmapped", 0.95))
        self.assertEqual(engine.get_state()["musical_response"], "happy")

    def test_wave_acknowledgement_does_not_replace_musical_response(self):
        engine = BehaviourEngine()
        engine.update(make_snapshot(1, "joy", 0.9))

        transitions = engine.update(
            make_snapshot(2, "joy", 0.9, wave_detected=True)
        )

        state = engine.get_state()
        self.assertEqual(state["musical_response"], "happy")
        self.assertEqual(state["social_response"], "acknowledging")
        self.assertEqual(
            state["overall_behaviour"],
            "acknowledging + happy",
        )
        self.assertEqual(
            transitions[0]["trigger"],
            "lyric_emotion=joy, confidence=0.900",
        )
        self.assertEqual(transitions[0]["overall_behaviour"], "happy")
        self.assertEqual(
            transitions[1]["overall_behaviour"],
            "acknowledging + happy",
        )


if __name__ == "__main__":
    unittest.main()
