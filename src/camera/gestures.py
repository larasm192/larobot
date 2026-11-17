"""Gesture recognition module for hand tracking."""

import math


def pythagoras(point_a, point_b):
    """Calculate the 2D distance between two landmarks."""
    return math.hypot(
        point_a.x - point_b.x,
        point_a.y - point_b.y,
    )


def is_palm_open(hand_landmarks):
    """Estimate whether the palm is open using finger geometry."""
    # MCP, DIP and TIP landmark indices.
    fingers = [
        (5, 7, 8),  # Index
        (9, 11, 12),  # Middle
        (13, 15, 16),  # Ring
        (17, 19, 20),  # Pinky
    ]

    # Thumb should be spread away from palm
    thumb_spread = pythagoras(hand_landmarks[4], hand_landmarks[17]) > pythagoras(
        hand_landmarks[5], hand_landmarks[17]
    )

    extended_fingers = 0

    finger_names = ["Index", "Middle", "Ring", "Pinky"]

    for (mcp_idx, dip_idx, tip_idx), name in zip(fingers, finger_names):
        mcp = hand_landmarks[mcp_idx]
        dip = hand_landmarks[dip_idx]
        tip = hand_landmarks[tip_idx]

        # Calculate distances between landmarks.
        mcp_to_tip = pythagoras(mcp, tip)
        mcp_to_dip = pythagoras(mcp, dip)

        distance_check = mcp_to_tip > mcp_to_dip
        vertical_check = tip.y < dip.y

        is_extended = distance_check and vertical_check

        # print(
        #     f"{name}: "
        #     f"MCP-tip={mcp_to_tip:.3f}, "
        #     f"MCP-DIP={mcp_to_dip:.3f}, "
        #     f"distance={distance_check}, "
        #     f"vertical={vertical_check}, "
        #     f"extended={is_extended}"
        # )

        # If the distance from MCP to fingertip is greater than the distance from MCP to DIP,
        # we consider the finger to be extended.
        if (
            mcp_to_tip > mcp_to_dip and tip.y < dip.y
        ):  # Ensure the finger is pointing upwards
            extended_fingers += 1

        # print(
        #     f"Extended fingers: {extended_fingers}/4 | "
        #     f"Thumb spread: {thumb_spread} | "
        #     f"Palm open: {extended_fingers == 4 and thumb_spread}"
        # )

    return extended_fingers >= 4 and thumb_spread
