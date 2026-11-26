import unittest

from src.audio.emotion_decider import EmotionDecider


class EmotionDeciderTests(unittest.TestCase):
    def test_uses_highest_scoring_non_neutral_emotion(self):
        classifier = lambda text, truncation: [[
            {"label": "neutral", "score": 0.72},
            {"label": "joy", "score": 0.18},
            {"label": "sadness", "score": 0.10},
        ]]
        decider = EmotionDecider(classifier)

        result = decider.add_segment(
            {"start": 0, "end": 20, "text": "some lyrics"}
        )

        self.assertEqual(result["label"], "joy")
        self.assertEqual(result["score"], 0.18)
        self.assertNotEqual(result["label"], "neutral")

    def test_all_neutral_window_does_not_publish_an_emotion(self):
        classifier = lambda text, truncation: [[
            {"label": "neutral", "score": 1.0},
        ]]
        decider = EmotionDecider(classifier)

        result = decider.add_segment(
            {"start": 0, "end": 20, "text": "some lyrics"}
        )

        self.assertIsNone(result)
        self.assertIsNone(decider.get_latest_emotion())


if __name__ == "__main__":
    unittest.main()
