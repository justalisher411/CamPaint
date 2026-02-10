import cv2
import numpy as np
import mediapipe as mp

# MediaPipe sozlamalari
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    model_complexity=1, 
    min_detection_confidence=0.85, 
    min_tracking_confidence=0.8
)

# Kamera sozlamalari
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# Chizish uchun mato
canvas = None
# Silliqlash uchun o'zgaruvchilar
prev_x, prev_y = 0, 0
curr_x, curr_y = 0, 0
smooth_factor = 0.65  # 0.1 (o'ta silliq) va 1.0 (silliqlashsiz) orasi

draw_color = (255, 0, 0) # BGR: Ko'k
thickness = 8

# Menyu elementlari
colors = [
    [40, 10, 240, 100, (255, 0, 0)],    # Ko'k
    [260, 10, 460, 100, (0, 255, 0)],   # Yashil
    [480, 10, 680, 100, (0, 0, 255)],   # Qizil
    [700, 10, 900, 100, (0, 255, 255)], # Sariq
    [920, 10, 1240, 100, (0, 0, 0)]     # O'CHIRG'ICH
]

while True:
    success, frame = cap.read()
    if not success: break
    frame = cv2.flip(frame, 1)
    
    if canvas is None:
        canvas = np.zeros_like(frame)

    # 1. Menyu interfeysini chizish (shaffofroq qilib)
    menu_overlay = frame.copy()
    for c in colors:
        cv2.rectangle(menu_overlay, (c[0], c[1]), (c[2], c[3]), c[4], cv2.FILLED)
        cv2.rectangle(menu_overlay, (c[0], c[1]), (c[2], c[3]), (255, 255, 255), 2)
    cv2.putText(menu_overlay, "ERASER", (1030, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    frame = cv2.addWeighted(menu_overlay, 0.7, frame, 0.3, 0)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        h, w, _ = frame.shape
        
        # Koordinatalar
        raw_x = int(hand_landmarks.landmark[8].x * w)
        raw_y = int(hand_landmarks.landmark[8].y * h)
        x2, y2 = int(hand_landmarks.landmark[12].x * w), int(hand_landmarks.landmark[12].y * h)

        # Barmoqlar holati
        index_up = hand_landmarks.landmark[8].y < hand_landmarks.landmark[6].y
        middle_up = hand_landmarks.landmark[12].y < hand_landmarks.landmark[10].y

        # A. TANLASH REJIMI (V-belgisi)
        if index_up and middle_up:
            prev_x, prev_y = 0, 0 # Koordinatani yangilaymiz
            if raw_y < 100:
                for i, c in enumerate(colors):
                    if c[0] < raw_x < c[2]:
                        draw_color = c[4]
                        thickness = 60 if i == 4 else 8
            cv2.rectangle(frame, (raw_x, raw_y - 25), (x2, y2 + 25), draw_color, cv2.FILLED)

        # B. SILLIQ CHIZISH REJIMI (Faqat ko'rsatkich barmog'i)
        elif index_up and not middle_up:
            if prev_x == 0 and prev_y == 0:
                curr_x, curr_y = raw_x, raw_y
            else:
                # Exponential Smoothing formulasi
                curr_x = prev_x + (raw_x - prev_x) * smooth_factor
                curr_y = prev_y + (raw_y - prev_y) * smooth_factor

            cv2.circle(frame, (int(curr_x), int(curr_y)), 10, draw_color, cv2.FILLED)

            if prev_x != 0:
                cv2.line(canvas, (int(prev_x), int(prev_y)), (int(curr_x), int(curr_y)), draw_color, thickness)
            
            prev_x, prev_y = curr_x, curr_y
        else:
            prev_x, prev_y = 0, 0

    # 2. Canvasni professional birlashtirish
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)

    img_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
    img_fg = cv2.bitwise_and(canvas, canvas, mask=mask)
    
    final_frame = cv2.add(img_bg, img_fg)

    cv2.imshow("Ultra Smooth Air Paint", final_frame)
    
    key = cv2.waitKey(1)
    if key == ord('q'): break
    if key == ord('c'): canvas = np.zeros_like(frame)

cap.release()
cv2.destroyAllWindows()
