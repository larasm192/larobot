import unittest
from unittest.mock import patch

from src.integration.behaviour_engine import (
    DANCE_DURATION_SECONDS,
    END_OF_SONG_QUIET_SECONDS,
    BehaviourEngine,
)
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
    audio_active=None,
):
    return SensorSnapshot(
        audio=AudioSensorData(
            emotion_timestamp=emotion_timestamp,
            lyric_emotion=emotion,
            lyric_emotion_confidence=confidence,
            active=audio_active,
        ),
        visual=VisualSensorData(wave_detected=wave_detected),
    )


class BehaviourEngineTests(unittest.TestCase):
    def test_end_of_song_resets_emotion_and_logs_event(self):
        engine = BehaviourEngine()

        with patch(
            "src.integration.behaviour_engine.time.monotonic",
            side_effect=[0.0, 1.0, 1.0 + END_OF_SONG_QUIET_SECONDS],
        ):
            engine.update(make_snapshot(1, "joy", 0.9, audio_active=True))
            engine.update(make_snapshot(audio_active=False))
            with self.assertLogs(
                "src.integration.behaviour_engine",
                level="INFO",
            ) as captured:
                transitions = engine.update(make_snapshot(audio_active=False))

        self.assertIn("End of song detected", captured.output[0])
        self.assertEqual(engine.get_state()["musical_response"], "listening")
        self.assertEqual(engine.get_state()["movement_response"], "dancing")
        self.assertEqual(len(transitions), 1)
        self.assertEqual(transitions[0]["trigger"], "end_of_song")
        self.assertEqual(transitions[0]["previous_behaviour"], "happy")
        self.assertEqual(transitions[0]["new_behaviour"], "listening")

    def test_dance_starts_after_sustained_quiet_following_audio(self):
        engine = BehaviourEngine()

        with patch(
            "src.integration.behaviour_engine.time.monotonic",
            side_effect=[
                0.0,
                1.0,
                1.0 + END_OF_SONG_QUIET_SECONDS - 0.01,
                4.0,
                5.0,
                5.0 + END_OF_SONG_QUIET_SECONDS - 0.01,
                5.0 + END_OF_SONG_QUIET_SECONDS,
            ],
        ):
            engine.update(make_snapshot(audio_active=True))
            engine.update(make_snapshot(audio_active=False))
            engine.update(make_snapshot(audio_active=False))
            self.assertEqual(
                engine.get_state()["movement_response"],
                "idle",
            )
            engine.update(make_snapshot(audio_active=True))
            engine.update(make_snapshot(audio_active=False))
            engine.update(make_snapshot(audio_active=False))
            engine.update(make_snapshot(audio_active=False))

            self.assertEqual(
                engine.get_state()["movement_response"],
                "dancing",
            )

    def test_dance_expires_once_until_audio_activity_rearms_it(self):
        engine = BehaviourEngine()

        dance_start = 1.0 + END_OF_SONG_QUIET_SECONDS
        dance_end = dance_start + DANCE_DURATION_SECONDS
        with patch(
            "src.integration.behaviour_engine.time.monotonic",
            side_effect=[
                0.0,
                1.0,
                dance_start,
                dance_end - 0.01,
                dance_end,
                20.0,
                21.0,
                22.0,
                22.0 + END_OF_SONG_QUIET_SECONDS,
            ],
        ):
            engine.update(make_snapshot(audio_active=True))
            engine.update(make_snapshot(audio_active=False))
            engine.update(make_snapshot(audio_active=False))
            self.assertEqual(
                engine.get_state()["movement_response"],
                "dancing",
            )

            engine.update(make_snapshot(audio_active=False))
            self.assertEqual(
                engine.get_state()["movement_response"],
                "dancing",
            )
            engine.update(make_snapshot(audio_active=False))
            self.assertEqual(
                engine.get_state()["movement_response"],
                "idle",
            )
            engine.update(make_snapshot(audio_active=False))
            self.assertEqual(
                engine.get_state()["movement_response"],
                "idle",
            )
            engine.update(make_snapshot(audio_active=True))
            engine.update(make_snapshot(audio_active=False))
            engine.update(make_snapshot(audio_active=False))

            self.assertEqual(
                engine.get_state()["movement_response"],
                "dancing",
            )

    def test_new_audio_cancels_dance_and_restarts_quiet_timer(self):
        engine = BehaviourEngine()

        with patch(
            "src.integration.behaviour_engine.time.monotonic",
            side_effect=[
                0.0,
                1.0,
                1.0 + END_OF_SONG_QUIET_SECONDS,
                5.0,
                6.0,
                6.0 + END_OF_SONG_QUIET_SECONDS - 0.01,
                6.0 + END_OF_SONG_QUIET_SECONDS,
            ],
        ):
            engine.update(make_snapshot(audio_active=True))
            engine.update(make_snapshot(audio_active=False))
            engine.update(make_snapshot(audio_active=False))
            self.assertEqual(
                engine.get_state()["movement_response"],
                "dancing",
            )

            engine.update(make_snapshot(audio_active=True))
            self.assertEqual(
                engine.get_state()["movement_response"],
                "idle",
            )
            engine.update(make_snapshot(audio_active=False))
            engine.update(make_snapshot(audio_active=False))
            self.assertEqual(
                engine.get_state()["movement_response"],
                "idle",
            )
            engine.update(make_snapshot(audio_active=False))

            self.assertEqual(
                engine.get_state()["movement_response"],
                "dancing",
            )

    def test_startup_quiet_does_not_start_dancing(self):
        engine = BehaviourEngine()

        with patch(
            "src.integration.behaviour_engine.time.monotonic",
            side_effect=[0.0, 3.0, 6.0],
        ):
            for _ in range(3):
                engine.update(make_snapshot(audio_active=False))

        self.assertEqual(
            engine.get_state()["movement_response"],
            "idle",
        )

    def test_updates_on_one_confident_emotion_and_ignores_unknown_labels(self):
        engine = BehaviourEngine()

        transitions = engine.update(make_snapshot(1, "joy", 0.35))
        self.assertEqual(len(transitions), 1)
        self.assertEqual(engine.get_state()["musical_response"], "happy")

        engine.update(make_snapshot(3, "sadness", 0.34))
        engine.update(make_snapshot(4, "sadness", 0.34))
        self.assertEqual(engine.get_state()["musical_response"], "happy")

        engine.update(make_snapshot(5, "unmapped", 0.95))
        engine.update(make_snapshot(6, "unmapped", 0.95))
        self.assertEqual(engine.get_state()["musical_response"], "happy")

    def test_wave_acknowledgement_does_not_replace_musical_response(self):
        engine = BehaviourEngine()
        emotion_transitions = engine.update(make_snapshot(1, "joy", 0.9))
        wave_transitions = engine.update(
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
            emotion_transitions[0]["trigger"],
            "lyric_emotion=joy, confidence=0.900",
        )
        self.assertEqual(emotion_transitions[0]["overall_behaviour"], "happy")
        self.assertEqual(
            wave_transitions[0]["overall_behaviour"],
            "acknowledging + happy",
        )


if __name__ == "__main__":
    unittest.main()
