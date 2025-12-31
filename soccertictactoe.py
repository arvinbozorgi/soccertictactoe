import cv2
import numpy as np
import pygame
from ultralytics import YOLO
import json
import os
from pathlib import Path
import time

VIDEO_SOURCE = 0
MODEL_PATH = "./runs/detect/train2/weights/best.pt"

SCRIPT_DIR = Path(__file__).parent.absolute()
CALIBRATION_FILE = SCRIPT_DIR / "calibration_data.json"

model = YOLO(MODEL_PATH)

GREEN = (0, 255, 0)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
RED = (0, 0, 255)
YELLOW = (255, 255, 0)

cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print("Error: Could not open video source.")
    exit()

pygame.init()
initial_width = 800
initial_height = 600
pygame_screen = pygame.display.set_mode((initial_width, initial_height), pygame.RESIZABLE)
pygame.display.set_caption("Soccer Tic-Tac-Toe")
font = pygame.font.Font(None, 100)
small_font = pygame.font.Font(None, 50)

def init_game_state():
    return {
        'board': [['' for _ in range(3)] for _ in range(3)],
        'current_player': 'X',
        'winner': None,
        'last_mark_time': time.time(),
        'hits': [],
        'current_throw': None,
        'throw_in_progress': False,
        'highest_point': None,
        'last_reset_time': time.time(),
        'game_end_time': None,
        'can_place_mark': True,
        'last_reset_time': time.time(),
        'game_end_time': None,
        'can_place_mark': True
    }

game_state = init_game_state()

def calculate_board_size(screen_width, screen_height):
    board_size = min(screen_width, screen_height) * 0.8
    offset_x = (screen_width - board_size) // 2
    offset_y = (screen_height - board_size) // 2
    cell_size = board_size // 3
    return board_size, offset_x, offset_y, cell_size

board_size, offset_x, offset_y, cell_size = calculate_board_size(initial_width, initial_height)

calibration_points_webcam = []
calibration_points_board = []
perspective_matrix = None
calibration_click_counter = 0

board = [['' for _ in range(3)] for _ in range(3)]
current_player = 'X'
last_mark_time = 0
winner = None

def save_calibration():
    if perspective_matrix is not None and len(calibration_points_webcam) == 4:
        calibration_data = {
            'perspective_matrix': perspective_matrix.tolist(),
            'calibration_points_webcam': calibration_points_webcam,
            'screen_size': (initial_width, initial_height)
        }
        try:
            with open(CALIBRATION_FILE, 'w') as f:
                json.dump(calibration_data, f)
            print(f"Calibration saved successfully to {CALIBRATION_FILE}")
        except Exception as e:
            print(f"Error saving calibration: {e}")

def load_calibration():
    global perspective_matrix, calibration_points_webcam
    try:
        if CALIBRATION_FILE.exists():
            with open(CALIBRATION_FILE, 'r') as f:
                calibration_data = json.load(f)
                perspective_matrix = np.array(calibration_data['perspective_matrix'])
                calibration_points_webcam = calibration_data['calibration_points_webcam']
                saved_screen_size = calibration_data['screen_size']

                if saved_screen_size != (initial_width, initial_height):
                    print("Warning: Screen size different from saved calibration")
                    return False

                print(f"Calibration loaded successfully from {CALIBRATION_FILE}")
                return True
    except Exception as e:
        print(f"Error loading calibration: {e}")
    return False

def calibration_click(event, x, y, flags, param):
    global calibration_click_counter, calibration_points_webcam
    if event == cv2.EVENT_LBUTTONDOWN:

        if calibration_click_counter < 4:
            calibration_points_webcam.append((x, y))
            print(f"Calibration point {calibration_click_counter + 1} added at ({x}, {y})")
            calibration_click_counter += 1

def reset_game():
    global game_state
    game_state = init_game_state()
    game_state['can_place_mark'] = False
    game_state['last_reset_time'] = time.time()
    print("Game reset! Wait 3 seconds before playing...")

    current_time = time.time()

    if game_state['winner'] is None:
        game_state['winner'] = check_winner()
        if game_state['winner']:
            print(f"Winner detected: {game_state['winner']}")
            game_state['game_end_time'] = time.time()
            print("Wait 3 seconds before playing again...")

    if game_state['winner']:
        display_winner_and_play_again(game_state['winner'])

        current_time = time.time()
        if game_state['game_end_time'] and (current_time - game_state['game_end_time']) >= 3:

            if results and len(results[0].boxes) > 0:
                reset_game()

    if not game_state['can_place_mark'] and not game_state['winner']:
        if current_time - game_state['last_reset_time'] >= 3:
            game_state['can_place_mark'] = True
            print("Ready for play!")

    if not game_state['winner'] and results and len(results[0].boxes) > 0:
        ball = results[0].boxes[0]
        x_center = int((ball.xyxy[0][0] + ball.xyxy[0][2]) / 2)
        y_center = int((ball.xyxy[0][1] + ball.xyxy[0][3]) / 2)

        cv2.circle(tracking_frame, (x_center, y_center), 15, (0, 255, 0), 2)

        if not calibration_mode:
            transformed_point = transform_point((x_center, y_center))

            if not game_state['throw_in_progress']:
                game_state['throw_in_progress'] = True
                game_state['highest_point'] = transformed_point
            elif transformed_point[1] < game_state['highest_point'][1]:
                game_state['highest_point'] = transformed_point
            elif transformed_point[1] > game_state['highest_point'][1] + 20:
                if (offset_x < game_state['highest_point'][0] < offset_x + 3 * cell_size and
                        offset_y < game_state['highest_point'][1] < offset_y + 3 * cell_size):
                    current_time = time.time()
                    if current_time - game_state['last_mark_time'] >= 3 and game_state['can_place_mark']:
                        game_state['hits'].append(game_state['highest_point'])

                        col = int((game_state['highest_point'][0] - offset_x) // cell_size)
                        row = int((game_state['highest_point'][1] - offset_y) // cell_size)

                        if game_state['board'][row][col] == '':
                            game_state['board'][row][col] = game_state['current_player']
                            game_state['current_player'] = 'O' if game_state['current_player'] == 'X' else 'X'
                            game_state['last_mark_time'] = current_time

                game_state['throw_in_progress'] = False
    else:
        game_state['throw_in_progress'] = False

def draw_board(screen, offset_x, offset_y, cell_size):

    for i in range(1, 3):
        pygame.draw.line(screen, WHITE,
                         (offset_x + i * cell_size, offset_y),
                         (offset_x + i * cell_size, offset_y + 3 * cell_size), 4)
        pygame.draw.line(screen, WHITE,
                         (offset_x, offset_y + i * cell_size),
                         (offset_x + 3 * cell_size, offset_y + i * cell_size), 4)

    for row in range(3):
        for col in range(3):
            if game_state['board'][row][col] == 'X':
                text_surface = font.render('X', True, YELLOW)
                text_rect = text_surface.get_rect(center=(offset_x + col * cell_size + cell_size // 2,
                                                        offset_y + row * cell_size + cell_size // 2))
                screen.blit(text_surface, text_rect)
            elif game_state['board'][row][col] == 'O':
                text_surface = font.render('O', True, WHITE)
                text_rect = text_surface.get_rect(center=(offset_x + col * cell_size + cell_size // 2,
                                                        offset_y + row * cell_size + cell_size // 2))
                screen.blit(text_surface, text_rect)

    point_radius = 5
    pygame.draw.circle(screen, GREEN, (offset_x, offset_y), point_radius)
    pygame.draw.circle(screen, GREEN, (offset_x + 3 * cell_size, offset_y), point_radius)
    pygame.draw.circle(screen, GREEN, (offset_x + 3 * cell_size, offset_y + 3 * cell_size), point_radius)
    pygame.draw.circle(screen, GREEN, (offset_x, offset_y + 3 * cell_size), point_radius)

def calibrate():
    global calibration_points_webcam, calibration_points_board, perspective_matrix, calibration_click_counter

    if calibration_click_counter == 4:
        board_points = np.float32([
            [offset_x, offset_y],
            [offset_x + 3 * cell_size, offset_y],
            [offset_x + 3 * cell_size, offset_y + 3 * cell_size],
            [offset_x, offset_y + 3 * cell_size]
        ])

        webcam_points = np.float32(calibration_points_webcam)
        perspective_matrix = cv2.getPerspectiveTransform(webcam_points, board_points)
        save_calibration()
        calibration_click_counter = 0
        return True
    return False

def transform_point(point):
    if perspective_matrix is not None:
        point_h = np.array([[[point[0], point[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(point_h, perspective_matrix)
        return (int(transformed[0][0][0]), int(transformed[0][0][1]))
    return point

def check_winner():

    for row in game_state['board']:
        if row[0] == row[1] == row[2] and row[0] != '':
            return row[0]

    for col in range(3):
        if (game_state['board'][0][col] == game_state['board'][1][col] ==
            game_state['board'][2][col] and game_state['board'][0][col] != ''):
            return game_state['board'][0][col]

    if (game_state['board'][0][0] == game_state['board'][1][1] ==
        game_state['board'][2][2] and game_state['board'][0][0] != ''):
        return game_state['board'][0][0]
    if (game_state['board'][0][2] == game_state['board'][1][1] ==
        game_state['board'][2][0] and game_state['board'][0][2] != ''):
        return game_state['board'][0][2]

    if all(cell != '' for row in game_state['board'] for cell in row):
        return 'Draw'

    return None

    if game_state['winner'] is None:
        game_state['winner'] = check_winner()
        if game_state['winner']:
            print(f"Winner detected: {game_state['winner']}")
            game_state['game_end_time'] = time.time()

    if game_state['winner']:
        display_winner_and_play_again(game_state['winner'])

        if results and len(results[0].boxes) > 0:
            reset_game()

    if game_state['winner'] is None:
        game_state['winner'] = check_winner()
        if game_state['winner']:
            print(f"Winner detected: {game_state['winner']}")

    if game_state['winner']:
        display_winner_and_play_again(game_state['winner'])

        if results and len(results[0].boxes) > 0:
            current_time = time.time()
            if current_time - game_state['last_reset_time'] >= 2:
                reset_game()

def display_winner_and_play_again(winner):
    screen_width, screen_height = pygame_screen.get_size()
    screen_center_x = screen_width // 2
    screen_center_y = screen_height // 2

    if winner == 'Draw':
        winner_text = "It's a Draw!"
    else:
        winner_text = f"{winner} bazee bordeh!"

    winner_surface = font.render(winner_text, True, WHITE)
    winner_rect = winner_surface.get_rect(center=(screen_center_x, screen_center_y - 30))

    play_again_surface = small_font.render("Toss ball anywhere to play again!", True, WHITE)
    play_again_rect = play_again_surface.get_rect(center=(screen_center_x, screen_center_y + 50))

    box_width = max(winner_rect.width, play_again_rect.width) + 40
    box_height = winner_rect.height + play_again_rect.height + 60

    box_rect = pygame.Rect(0, 0, box_width, box_height)
    box_rect.center = (screen_center_x, screen_center_y)

    s = pygame.Surface((box_width, box_height), pygame.SRCALPHA)
    s.fill((0, 0, 0, 180))

    pygame_screen.blit(s, box_rect.topleft)
    pygame_screen.blit(winner_surface, winner_rect)
    pygame_screen.blit(play_again_surface, play_again_rect)

running = True
calibration_mode = not load_calibration()

cv2.namedWindow("Ball Tracking")
if calibration_mode:
    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", calibration_click)

while running:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    pygame_screen.fill(BLACK)
    draw_board(pygame_screen, offset_x, offset_y, cell_size)

    results = model.predict(frame, conf=0.5)

    if game_state['winner'] is None:
        game_state['winner'] = check_winner()
        if game_state['winner']:
            print(f"Winner detected: {game_state['winner']}")
            game_state['game_end_time'] = time.time()

    if game_state['winner']:
        display_winner_and_play_again(game_state['winner'])

        current_time = time.time()
        if game_state['game_end_time'] and (current_time - game_state['game_end_time']) >= 3:
            if results and len(results[0].boxes) > 0:
                reset_game()

    tracking_frame = frame.copy()

    if calibration_mode:
        calibration_frame = frame.copy()
        for i, point in enumerate(calibration_points_webcam):
            cv2.circle(calibration_frame, point, 5, (0, 255, 0), -1)
            cv2.putText(calibration_frame, str(i + 1),
                        (point[0] + 10, point[1] + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(calibration_frame,
                    f"Click the 4 corners clockwise from top-left ({calibration_click_counter}/4)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Calibration", calibration_frame)

        if calibration_click_counter == 4:
            if calibrate():
                calibration_mode = False
                cv2.destroyWindow("Calibration")

    if results and len(results[0].boxes) > 0 and not game_state['winner']:
        ball = results[0].boxes[0]
        x_center = int((ball.xyxy[0][0] + ball.xyxy[0][2]) / 2)
        y_center = int((ball.xyxy[0][1] + ball.xyxy[0][3]) / 2)

        cv2.circle(tracking_frame, (x_center, y_center), 15, (0, 255, 0), 2)

        if not calibration_mode:
            transformed_point = transform_point((x_center, y_center))

            if not game_state['throw_in_progress']:
                game_state['throw_in_progress'] = True
                game_state['highest_point'] = transformed_point
            elif transformed_point[1] < game_state['highest_point'][1]:
                game_state['highest_point'] = transformed_point
            elif transformed_point[1] > game_state['highest_point'][1] + 20:
                if (offset_x < game_state['highest_point'][0] < offset_x + 3 * cell_size and
                        offset_y < game_state['highest_point'][1] < offset_y + 3 * cell_size):
                    current_time = time.time()
                    if current_time - game_state['last_mark_time'] >= 3:
                        game_state['hits'].append(game_state['highest_point'])

                        col = int((game_state['highest_point'][0] - offset_x) // cell_size)
                        row = int((game_state['highest_point'][1] - offset_y) // cell_size)

                        if game_state['board'][row][col] == '':
                            game_state['board'][row][col] = game_state['current_player']
                            game_state['current_player'] = 'O' if game_state['current_player'] == 'X' else 'X'
                            game_state['last_mark_time'] = current_time

                game_state['throw_in_progress'] = False
    else:
        game_state['throw_in_progress'] = False

    cv2.imshow("Ball Tracking", tracking_frame)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_c:
                calibration_mode = True
                calibration_points_webcam = []
                calibration_click_counter = 0
                perspective_matrix = None
                game_state = init_game_state()
                cv2.namedWindow("Calibration")
                cv2.setMouseCallback("Calibration", calibration_click)
            elif event.key == pygame.K_s:
                save_calibration()
            elif event.key == pygame.K_r:
                reset_game()
        elif event.type == pygame.VIDEORESIZE:
            new_width, new_height = event.size
            board_size, offset_x, offset_y, cell_size = calculate_board_size(new_width, new_height)
            pygame_screen = pygame.display.set_mode((new_width, new_height), pygame.RESIZABLE)

    pygame.display.flip()

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.quit()