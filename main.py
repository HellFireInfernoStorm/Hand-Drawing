import pygame.freetype
from config import *
import cv2
import enum

import mediapipe as mp
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark as HAND_LANDMARKS
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections

import pygame
import pygame.locals
import pygame.freetype

HAND_CONNECTIONS = HandLandmarksConnections.HAND_CONNECTIONS

# Convert mediapipe normalized coordinate to screen-space pygame vector
def denormalize(coords, width, height):
    return pygame.Vector2(coords.x * width, coords.y * height)

# Convert a mediapipe coordinate to a pygame 2d vector
def coordToVec2(coord):
    return pygame.Vector2(coord.x, coord.y)

# Convert a mediapipe coordinate to a pygame 3d vector
def coordToVec3(coord):
    return pygame.Vector3(coord.x, coord.y, coord.z)

# Get the negative of a rgb color triple
def negativeColor(color):
    return (255 - color[0], 255 - color[1], 255 - color[2], 255)

# Enum to list gestures
class Gestures(enum.IntEnum):
    NONE = 0
    INDEX_PINCH = 1
    PINKY_PINCH = 2
    FLIPOFF = 3

# Detect gestures based on worldLandmarks
def detectGesture(worldLandmarks):
    landmarks = [coordToVec3(landmark) for landmark in worldLandmarks]

    wrist = landmarks[HAND_LANDMARKS.WRIST]
    thumb = landmarks[HAND_LANDMARKS.THUMB_TIP]
    index = landmarks[HAND_LANDMARKS.INDEX_FINGER_TIP]
    middle = landmarks[HAND_LANDMARKS.MIDDLE_FINGER_TIP]
    ring = landmarks[HAND_LANDMARKS.RING_FINGER_TIP]
    pinky = landmarks[HAND_LANDMARKS.PINKY_TIP]

    if wrist.distance_squared_to(middle) > 0.025 and wrist.distance_squared_to(index) < 0.02 and wrist.distance_squared_to(ring) < 0.02 and wrist.distance_squared_to(pinky) < 0.02:
        return Gestures.FLIPOFF

    if thumb.distance_squared_to(pinky) < 0.002:
        return Gestures.PINKY_PINCH

    if thumb.distance_squared_to(index) < 0.002:
        return Gestures.INDEX_PINCH
    
    return Gestures.NONE

def main():
    # Initialize pygame window
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption('Demo')

    # Initialize background layer
    backgroundLayer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
    backgroundLayer.set_alpha(BACKGROUND_ALPHA)

    # Initialize hand mesh layer
    handmeshLayer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), flags=pygame.SRCALPHA)

    # Initialize foreground layer
    foregroundLayer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), flags=pygame.SRCALPHA)
    foregroundLayer.fill((0, 0, 0, 0))
    
    # Initialize ui layer
    uiLayer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), flags=pygame.SRCALPHA)
    uiLayer.fill((0, 0, 0, 0))

    # Initialize pygame clock
    clock = pygame.time.Clock()

    # Initialize pygame font
    font = pygame.freetype.Font(FONT_PATH)

    # Initialize drawing variables
    drawingColor = INITIAL_COLOR
    drawingColorNegative = negativeColor(drawingColor)
    drawingRadius = INITIAL_RADIUS

    prevPos = None
    prevPosTS = None

    # Initialize flags
    drawFlg = True

    # Initialize opencv
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Initialize mediapipe
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        num_hands = MAX_HANDS
    )
    detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    running = True
    while running:
        # Retrieve opencv webcam frame
        ret, frame = cap.read()
        if not ret:
            print('No frame')
            continue

        # Transform frame
        frame = cv2.flip(frame, 1) # Flip to mimic mirroring
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # Convert to RGB

        # Process frame using mediapipe
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame))
        handsLandmarks = [[denormalize(landmark, SCREEN_WIDTH, SCREEN_HEIGHT) for landmark in hand] for hand in result.hand_landmarks]
        numHands = len(result.hand_landmarks)

        # Add frame to background
        frame = cv2.resize(frame, (SCREEN_WIDTH, SCREEN_HEIGHT)) # Resize to screen dimensions
        pygame.surfarray.blit_array(backgroundLayer, frame.swapaxes(0, 1))

        # Draw hand meshes
        handmeshLayer.fill((0, 0, 0, 0))
        for landmarks in handsLandmarks:
            # Draw connections
            for con in HAND_CONNECTIONS:
                pygame.draw.line(handmeshLayer, LANDMARK_CONNECTION_COLOR, landmarks[con.start], landmarks[con.end], LANDMARK_CONNECTION_WIDTH)
            # Draw landmarks
            for coord in landmarks:
                pygame.draw.circle(handmeshLayer, LANDMARK_COLOR, coord, LANDMARK_RADIUS)

        # Reset previous position data if enough time has passed
        if prevPos is not None and pygame.time.get_ticks() - prevPosTS > 300:
            prevPos = None
            prevPosTS = None

        # Gesture controls
        for idx in range(numHands):
            # Detect gesture
            gesture = detectGesture(result.hand_world_landmarks[idx])

            landmarks = handsLandmarks[idx]
            # Perform gesture based actions
            if gesture == Gestures.INDEX_PINCH and drawFlg:
                # Draw dot
                avgPos = (landmarks[HAND_LANDMARKS.THUMB_TIP] + landmarks[HAND_LANDMARKS.INDEX_FINGER_TIP]) // 2
                pygame.draw.circle(foregroundLayer, drawingColor, avgPos, drawingRadius)

                # Draw line to previous position if exists
                if prevPos is not None:
                    pygame.draw.line(foregroundLayer, drawingColor, prevPos, avgPos, drawingRadius * 2)
                
                # Update previous position record
                prevPos = avgPos
                prevPosTS = pygame.time.get_ticks()

            if gesture == Gestures.PINKY_PINCH:
                pass

            elif gesture == Gestures.FLIPOFF:
                foregroundLayer.fill((0, 0, 0, 0))

        # Render UI
        pygame.draw.circle(uiLayer, drawingColor, COLOR_PREVIEW_POS, COLOR_PREVIEW_RADIUS)

        # Render
        screen.fill(BASE_COLOR)              # Base color
        screen.blit(backgroundLayer, (0, 0)) # Background
        screen.blit(handmeshLayer, (0, 0))   # Hand mesh
        screen.blit(foregroundLayer, (0, 0)) # Foreground
        screen.blit(uiLayer, (0, 0))         # UI

        # Output to window
        pygame.display.flip()
        # Maintain framerate
        clock.tick(60)

        # Pygame event handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.locals.K_SPACE:
                    foregroundLayer.fill((0, 0, 0, 0))

    pygame.quit()

if __name__ == '__main__':
    main()
