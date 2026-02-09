import asyncio
import pygame
import pygame.freetype
from config import *
import cv2
import enum

import mediapipe as mp
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark as HAND_LANDMARKS
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections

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

# Enum to list gestures
class Gestures(enum.IntEnum):
    NONE = enum.auto()
    INDEX_PINCH = enum.auto()
    PINKY_PINCH = enum.auto()
    MIDDLE_PINCH = enum.auto()
    RING_PINCH = enum.auto()
    FLIPOFF = enum.auto()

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

    if thumb.distance_squared_to(pinky) < 0.001:
        return Gestures.PINKY_PINCH

    if thumb.distance_squared_to(middle) < 0.001:
        return Gestures.MIDDLE_PINCH
    
    if thumb.distance_squared_to(ring) < 0.001:
        return Gestures.RING_PINCH

    if thumb.distance_squared_to(index) < 0.001:
        return Gestures.INDEX_PINCH
    
    return Gestures.NONE

class HandDrawingApp:
    def __init__(self):
        # Initialize pygame window
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption('Air Drawing')

        # Initialize layers
        self.backgroundLayer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
        self.backgroundLayer.set_alpha(BACKGROUND_ALPHA)

        self.handmeshLayer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), flags=pygame.SRCALPHA)
        self.foregroundLayer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), flags=pygame.SRCALPHA)
        self.foregroundLayer.fill((0, 0, 0, 0))
        self.uiLayer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), flags=pygame.SRCALPHA)
        self.uiLayer.fill((0, 0, 0, 0))

        # Utilities
        self.clock = pygame.time.Clock()
        self.font = pygame.freetype.Font(FONT_PATH)

        # State
        self.active_color_enum = Colors.BLACK
        self.drawing_radius = INITIAL_RADIUS
        self.prev_pos = None
        self.prev_pos_ts = 0
        self.draw_flag = True
        self.last_erase_ts = 0
        self.last_color_change_ts = 0

        # Computer Vision
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

        self.latest_result = None
        self.latest_result_ts = None
        
        self.setup_mediapipe()

    def setup_mediapipe(self):
        def on_result(result, output_image, timestamp_ms):
            self.latest_result = result
            self.latest_result_ts = timestamp_ms

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
            num_hands=MAX_HANDS,
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            result_callback=on_result,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def erase_screen(self):
        self.foregroundLayer.fill((0, 0, 0, 0))
        self.last_erase_ts = pygame.time.get_ticks()

    async def modify_background_and_mesh(self, frame, handsLandmarks):
        # Add frame to background
        frame_resized = cv2.resize(frame, (SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.surfarray.blit_array(self.backgroundLayer, frame_resized.swapaxes(0, 1))

        # Draw hand meshes
        self.handmeshLayer.fill((0, 0, 0, 0))
        for landmarks in handsLandmarks:
            # Draw connections
            for con in HAND_CONNECTIONS:
                pygame.draw.line(self.handmeshLayer, LANDMARK_CONNECTION_COLOR, landmarks[con.start], landmarks[con.end], LANDMARK_CONNECTION_WIDTH)
            # Draw landmarks
            for coord in landmarks:
                pygame.draw.circle(self.handmeshLayer, LANDMARK_COLOR, coord, LANDMARK_RADIUS)
        
        # Asyncio sleep to allow other tasks to run if this were heavier
        await asyncio.sleep(0)

    async def modify_ui(self):
        self.uiLayer.fill((0, 0, 0, 0))
        current_drawing_color = self.active_color_enum.addAlpha(255)
        pygame.draw.circle(self.uiLayer, current_drawing_color, COLOR_PREVIEW_POS, COLOR_PREVIEW_RADIUS)
        
        # Render color name
        text = self.active_color_enum.name
        text_rect = self.font.get_rect(text, size=14)
        text_pos = (
            COLOR_PREVIEW_POS.x - text_rect.width // 2, 
            COLOR_PREVIEW_POS.y + COLOR_PREVIEW_RADIUS + 5
        )
        self.font.render_to(self.uiLayer, text_pos, text, fgcolor=(255, 255, 255), size=14)
        
        await asyncio.sleep(0)

    async def modify_foreground(self, handsLandmarks, worldLandmarks):
        current_time = pygame.time.get_ticks()
        
        # Check if interactions are paused due to erasing
        if current_time - self.last_erase_ts < ERASE_SLEEP_MS:
            return

        # Reset previous position data if enough time has passed
        if self.prev_pos is not None and current_time - self.prev_pos_ts > 300:
            self.prev_pos = None
            self.prev_pos_ts = 0

        current_drawing_color = self.active_color_enum.addAlpha(255)

        numHands = len(handsLandmarks)
        for idx in range(numHands):
            gesture = detectGesture(worldLandmarks[idx])
            landmarks = handsLandmarks[idx]

            # Index Pinch: Draw
            if gesture == Gestures.INDEX_PINCH and self.draw_flag:
                avgPos = (landmarks[HAND_LANDMARKS.THUMB_TIP] + landmarks[HAND_LANDMARKS.INDEX_FINGER_TIP]) // 2
                pygame.draw.circle(self.foregroundLayer, current_drawing_color, avgPos, self.drawing_radius)

                if self.prev_pos is not None:
                    pygame.draw.line(self.foregroundLayer, current_drawing_color, self.prev_pos, avgPos, self.drawing_radius * 2)
                
                self.prev_pos = avgPos
                self.prev_pos_ts = current_time

            # Ring Pinch: Rainbow Draw
            elif gesture == Gestures.RING_PINCH and self.draw_flag:
                self.active_color_enum = self.active_color_enum.next()
                current_drawing_color = self.active_color_enum.addAlpha(255)
                
                avgPos = (landmarks[HAND_LANDMARKS.THUMB_TIP] + landmarks[HAND_LANDMARKS.RING_FINGER_TIP]) // 2
                pygame.draw.circle(self.foregroundLayer, current_drawing_color, avgPos, self.drawing_radius)

                if self.prev_pos is not None:
                    pygame.draw.line(self.foregroundLayer, current_drawing_color, self.prev_pos, avgPos, self.drawing_radius * 2)
                
                self.prev_pos = avgPos
                self.prev_pos_ts = current_time

            # Pinky Pinch: Erase
            elif gesture == Gestures.PINKY_PINCH:
                self.erase_screen()
                return # Exit loop to enforce pause

            # Flipoff: Erase
            elif gesture == Gestures.FLIPOFF:
                self.erase_screen()
                return

            # Middle Pinch: Change Color
            elif gesture == Gestures.MIDDLE_PINCH:
                if current_time - self.last_color_change_ts > 300: # Debounce color change
                    self.active_color_enum = self.active_color_enum.next()
                    self.last_color_change_ts = current_time
        
        await asyncio.sleep(0)

    async def render(self):
        self.screen.fill(BASE_COLOR)
        self.screen.blit(self.backgroundLayer, (0, 0))
        self.screen.blit(self.handmeshLayer, (0, 0))
        self.screen.blit(self.foregroundLayer, (0, 0))
        self.screen.blit(self.uiLayer, (0, 0))
        pygame.display.flip()
        await asyncio.sleep(0)

    async def run(self):
        running = True
        while running:
            ret, frame = self.cap.read()
            if not ret:
                print('No frame')
                await asyncio.sleep(0.1)
                continue

            timestamp_ms = int(pygame.time.get_ticks())

            # Transform frame
            frame = cv2.flip(frame, 1)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Async detect
            self.detector.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame), timestamp_ms)

            # Retrieve results
            result = self.latest_result
            handsLandmarks = []
            worldLandmarks = []
            
            # Mediapipe sometimes returns None if no hands detected, or old result
            if result and (self.latest_result_ts is not None and (timestamp_ms - self.latest_result_ts) <= 200):
                handsLandmarks = [[denormalize(landmark, SCREEN_WIDTH, SCREEN_HEIGHT) for landmark in hand] for hand in result.hand_landmarks]
                worldLandmarks = result.hand_world_landmarks

            # Run asynchronous processes
            await asyncio.gather(
                self.modify_background_and_mesh(frame, handsLandmarks),
                self.modify_ui(),
                self.modify_foreground(handsLandmarks, worldLandmarks)
            )

            # Render
            await self.render()

            # Maintain framerate
            self.clock.tick(60)

            # Event handling
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.locals.K_SPACE:
                        self.erase_screen()

        pygame.quit()
        self.cap.release()

if __name__ == '__main__':
    app = HandDrawingApp()
    asyncio.run(app.run())
