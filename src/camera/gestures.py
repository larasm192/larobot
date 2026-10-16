def is_palm_open(hand_landmarks):
    """
    Determines if the palm is open based on the hand landmarks.
    """
    
    finger_tips = [8, 12, 16, 20]
    finger_joints = [6, 10, 14, 18]

    # In image coordinates, y decreases as you move upwards
    extended_fingers = sum(
        hand_landmarks[tip].y < hand_landmarks[joint].y
        for tip, joint in zip(finger_tips, finger_joints)
    )

    # Thumb should be spread away from palm
    # Compare tip (4) with base joint (2).
    thumb_spread = (
        abs(hand_landmarks[4].x - hand_landmarks[2].x) > 0.08
    )

    return extended_fingers == 4 and thumb_spread
