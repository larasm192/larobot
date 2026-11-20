#pragma once

// Initializes the camera peripheral with our pin mapping and performance
// settings. Returns true on success. On failure, prints the error and
// returns false so setup() can decide whether to continue.
bool initCamera();
