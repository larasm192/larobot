import unittest
from unittest.mock import patch

from src.integration.behaviour_engine import (
    DANCE_DURATION_SECONDS,
    END_OF_SONG_COOLDOWN_SECONDS,
    END_OF_SONG_QUIET_SECONDS,
    PERFORMER_ARRIVAL_RESPONSE_SECONDS,
    PLAYBACK_REARM_SECONDS,
    SOCIAL_ACKNOWLEDGEMENT_SECONDS,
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
    arrival_timestamp=None,
):
    return SensorSnapshot(
        audio=AudioSensorData(
            emotion_timestamp=emotion_timestamp,
            lyric_emotion=emotion,
            lyric_emotion_confidence=confidence,
            active=audio_active,
        ),
        visual=VisualSensorData(
            wave_detected=wave_detected,
            performer_arrival_timestamp=arrival_timestamp,
        ),
    )


class BehaviourEngineTests(unittest.TestCase):
    def test_end_of_song_is_excited_until_servo_stops(self):
        engine = BehaviourEngine()

        with patch(
            "src.integration.behaviour_engine.time.monotonic",
            side_effect=[
                0.0,
                1.0,
                1.0 + END_OF_SONG_QUIET_SECONDS,
                1.0 + END_OF_SONG_QUIET_SECONDS + DANCE_DURATION_SECONDS,
            ],
        ):
            engine.update(make_snapshot(1, "joy", 0.9, audio_active=True))
            engine.update(make_snapshot(audio_active=False))
            with self.assertLogs(
                "src.integration.behaviour_engine",
                level="INFO",
            ) as captured:
                end_transitions = engine.update(
                    make_snapshot(audio_active=False)
                )
                self.assertEqual(
                    engine.get_state()["musical_response"],
                    "excited",
                )
                servo_stop_transitions = engine.update(
                    make_snapshot(audio_active=False)
                )

        self.assertIn("End of song detected", captured.output[0])
        self.assertEqual(engine.get_state()["musical_response"], "listening")
        self.assertEqual(engine.get_state()["movement_response"], "idle")
        self.assertEqual(len(end_transitions), 1)
        self.assertEqual(end_transitions[0]["trigger"], "end_of_song")
        self.assertEqual(end_transitions[0]["previous_behaviour"], "happy")
        self.assertEqual(end_transitions[0]["new_behaviour"], "excited")
        self.assertEqual(len(servo_stop_transitions), 1)
        self.assertEqual(
            servo_stop_transitions[0]["trigger"],
            "servo_motion_complete",
        )
        self.assertEqual(
            servo_stop_transitions[0]["previous_behaviour"],
            "excited",
        )
        self.assertEqual(
            servo_stop_transitions[0]["new_behaviour"],
            "listening",
        )
        self.assertFalse(engine.servo_active)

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

    def test_servo_spikes_and_cooldown_noise_cannot_retrigger_end_of_song(self):
        engine = BehaviourEngine()

        with patch(
            "src.integration.behaviour_engine.time.monotonic",
            side_effect=[
                0.0,
                1.0,
                1.0 + END_OF_SONG_QUIET_SECONDS,
                5.0,
                1.0 + END_OF_SONG_QUIET_SECONDS + DANCE_DURATION_SECONDS,
                10.0,
                (
                    1.0
                    + END_OF_SONG_QUIET_SECONDS
                    + DANCE_DURATION_SECONDS
                    + END_OF_SONG_COOLDOWN_SECONDS
                ),
                12.0,
                15.0,
            ],
        ):
            with self.assertLogs(
                "src.integration.behaviour_engine",
                level="INFO",
            ) as captured:
                engine.update(make_snapshot(audio_active=True))
                engine.update(make_snapshot(audio_active=False))
                engine.update(make_snapshot(audio_active=False))
                engine.update(make_snapshot(audio_active=True))
                engine.update(make_snapshot(audio_active=True))
                engine.update(make_snapshot(audio_active=False))
                engine.update(make_snapshot(audio_active=False))
                engine.update(make_snapshot(audio_active=False))

        self.assertIn("PLAYING -> SERVO_ACTIVE", "\n".join(captured.output))
        self.assertIn("SERVO_ACTIVE -> COOLDOWN", "\n".join(captured.output))
        self.assertIn(
            "COOLDOWN -> WAITING_FOR_PLAYBACK",
            "\n".join(captured.output),
        )
        self.assertEqual(
            engine._detection_state.value,
            "WAITING_FOR_PLAYBACK",
        )
        self.assertEqual(engine.get_state()["movement_response"], "idle")
        self.assertEqual(
            sum(
                "End of song detected" in line
                for line in captured.output
            ),
            1,
        )

    def test_sustained_new_audio_rearms_and_can_end_normally(self):
        engine = BehaviourEngine()

        with patch(
            "src.integration.behaviour_engine.time.monotonic",
            side_effect=[
                0.0,
                1.0,
                1.0 + END_OF_SONG_QUIET_SECONDS,
                1.0 + END_OF_SONG_QUIET_SECONDS + DANCE_DURATION_SECONDS,
                (
                    1.0
                    + END_OF_SONG_QUIET_SECONDS
                    + DANCE_DURATION_SECONDS
                    + END_OF_SONG_COOLDOWN_SECONDS
                ),
                11.0,
                11.0 + PLAYBACK_REARM_SECONDS - 0.01,
                11.0 + PLAYBACK_REARM_SECONDS,
                13.0,
                13.0 + END_OF_SONG_QUIET_SECONDS,
            ],
        ):
            engine.update(make_snapshot(audio_active=True))
            engine.update(make_snapshot(audio_active=False))
            engine.update(make_snapshot(audio_active=False))
            engine.update(make_snapshot(audio_active=False))
            engine.update(make_snapshot(audio_active=False))
            engine.update(make_snapshot(audio_active=True))
            engine.update(make_snapshot(audio_active=True))
            with self.assertLogs(
                "src.integration.behaviour_engine",
                level="INFO",
            ) as captured:
                engine.update(make_snapshot(audio_active=True))
                engine.update(make_snapshot(audio_active=False))
                engine.update(make_snapshot(audio_active=False))

        logs = "\n".join(captured.output)
        self.assertIn("WAITING_FOR_PLAYBACK -> PLAYING", logs)
        self.assertIn("PLAYING -> SERVO_ACTIVE", logs)
        self.assertEqual(engine.get_state()["movement_response"], "dancing")

    def test_cooldown_tracks_configured_servo_duration(self):
        engine = BehaviourEngine(cooldown_seconds=0.5)

        with (
            patch(
                "src.integration.behaviour_engine.DANCE_DURATION_SECONDS",
                2.0,
            ),
            patch(
                "src.integration.behaviour_engine.time.monotonic",
                side_effect=[
                    0.0,
                    1.0,
                    1.0 + END_OF_SONG_QUIET_SECONDS,
                    1.0 + END_OF_SONG_QUIET_SECONDS + 2.0 - 0.01,
                    1.0 + END_OF_SONG_QUIET_SECONDS + 2.0,
                    (
                        1.0
                        + END_OF_SONG_QUIET_SECONDS
                        + 2.0
                        + 0.5
                    ),
                ],
            ),
        ):
            engine.update(make_snapshot(audio_active=True))
            engine.update(make_snapshot(audio_active=False))
            engine.update(make_snapshot(audio_active=False))
            engine.update(make_snapshot(audio_active=True))
            with self.assertLogs(
                "src.integration.behaviour_engine",
                level="INFO",
            ) as captured:
                engine.update(make_snapshot(audio_active=True))
                engine.update(make_snapshot(audio_active=False))

        logs = "\n".join(captured.output)
        self.assertIn("SERVO_ACTIVE -> COOLDOWN", logs)
        self.assertIn("COOLDOWN -> WAITING_FOR_PLAYBACK", logs)
        self.assertEqual(
            engine._detection_state.value,
            "WAITING_FOR_PLAYBACK",
        )

    def test_wave_servo_noise_is_ignored_until_playback_rearms(self):
        engine = BehaviourEngine()
        wave_started_at = 1.0
        wave_finished_at = wave_started_at + SOCIAL_ACKNOWLEDGEMENT_SECONDS
        cooldown_finished_at = (
            wave_finished_at + END_OF_SONG_COOLDOWN_SECONDS
        )

        with patch(
            "src.integration.behaviour_engine.time.monotonic",
            side_effect=[
                0.0,
                wave_started_at,
                1.5,
                wave_finished_at,
                cooldown_finished_at - 0.01,
                cooldown_finished_at,
                cooldown_finished_at + 0.5,
                cooldown_finished_at + 1.5,
                cooldown_finished_at + 2.5,
                cooldown_finished_at + 2.5 + END_OF_SONG_QUIET_SECONDS,
            ],
        ):
            with self.assertLogs(
                "src.integration.behaviour_engine",
                level="INFO",
            ) as captured:
                engine.update(make_snapshot(audio_active=True))
                engine.update(
                    make_snapshot(
                        wave_detected=True,
                        audio_active=False,
                    )
                )
                engine.update(make_snapshot(audio_active=True))
                engine.update(make_snapshot(audio_active=False))
                engine.update(make_snapshot(audio_active=True))
                engine.update(make_snapshot(audio_active=False))
                engine.update(make_snapshot(audio_active=True))
                engine.update(make_snapshot(audio_active=True))
                engine.update(make_snapshot(audio_active=False))
                engine.update(make_snapshot(audio_active=False))

        logs = "\n".join(captured.output)
        self.assertIn("PLAYING -> SERVO_ACTIVE", logs)
        self.assertIn("SERVO_ACTIVE -> COOLDOWN", logs)
        self.assertIn("COOLDOWN -> WAITING_FOR_PLAYBACK", logs)
        self.assertIn("WAITING_FOR_PLAYBACK -> PLAYING", logs)
        self.assertEqual(
            sum("End of song detected" in line for line in captured.output),
            1,
        )
        self.assertEqual(
            engine._detection_state.value,
            "SERVO_ACTIVE",
        )
        self.assertTrue(engine.servo_active)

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

    def test_arrival_response_expires_and_latest_lyric_emotion_resumes(self):
        engine = BehaviourEngine()

        with patch(
            "src.integration.behaviour_engine.time.monotonic",
            side_effect=[
                0.0,
                1.0,
                PERFORMER_ARRIVAL_RESPONSE_SECONDS - 0.01,
                PERFORMER_ARRIVAL_RESPONSE_SECONDS,
            ],
        ):
            engine.update(make_snapshot(arrival_timestamp=0.0))
            self.assertEqual(engine.get_state()["overall_behaviour"], "surprised")

            engine.update(
                make_snapshot(
                    1.0,
                    "joy",
                    0.9,
                    arrival_timestamp=0.0,
                )
            )
            self.assertEqual(engine.get_state()["musical_response"], "happy")
            self.assertEqual(engine.get_state()["overall_behaviour"], "surprised")

            engine.update(make_snapshot(arrival_timestamp=0.0))
            self.assertEqual(engine.get_state()["overall_behaviour"], "surprised")

            engine.update(make_snapshot(arrival_timestamp=0.0))

        state = engine.get_state()
        self.assertEqual(state["arrival_response"], "idle")
        self.assertEqual(state["overall_behaviour"], "happy")

    def test_wave_priority_over_arrival_and_arrival_expiry_resume_music(self):
        engine = BehaviourEngine()

        with patch(
            "src.integration.behaviour_engine.time.monotonic",
            side_effect=[
                0.0,
                SOCIAL_ACKNOWLEDGEMENT_SECONDS + 0.01,
                PERFORMER_ARRIVAL_RESPONSE_SECONDS + 0.01,
            ],
        ):
            engine.update(
                make_snapshot(
                    wave_detected=True,
                    arrival_timestamp=0.0,
                )
            )
            state = engine.get_state()
            self.assertEqual(state["social_response"], "acknowledging")
            self.assertEqual(
                state["overall_behaviour"],
                "acknowledging + listening",
            )

            engine.update(
                make_snapshot(
                    wave_detected=False,
                    arrival_timestamp=0.0,
                )
            )
            self.assertEqual(engine.get_state()["overall_behaviour"], "surprised")

            engine.update(make_snapshot(arrival_timestamp=0.0))

        state = engine.get_state()
        self.assertEqual(state["arrival_response"], "idle")
        self.assertEqual(state["overall_behaviour"], "listening")

    def test_expired_arrival_event_does_not_replace_current_expression(self):
        engine = BehaviourEngine()

        with patch(
            "src.integration.behaviour_engine.time.monotonic",
            return_value=PERFORMER_ARRIVAL_RESPONSE_SECONDS + 1,
        ):
            engine.update(
                make_snapshot(
                    1.0,
                    "sadness",
                    0.9,
                    arrival_timestamp=0.0,
                )
            )

        self.assertEqual(engine.get_state()["arrival_response"], "idle")
        self.assertEqual(engine.get_state()["overall_behaviour"], "sad")


if __name__ == "__main__":
    unittest.main()
