import cv2, glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as anim

if True:
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path="hellonearth/assets/depth_anything_v2.tflite")
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    def throw_into_estimator(image):
        input_tensor = image.astype(np.float32) / 255.
        input_tensor = np.expand_dims(input_tensor, axis=0)
        interpreter.set_tensor(input_details[0]['index'], input_tensor)
        interpreter.invoke()
        return interpreter.get_tensor(output_details[0]['index'])[0]

# basis = cv2.imread('test_imgs/a1.jpeg')
# basis = cv2.resize(basis, (256, 256))
# basis = cv2.cvtColor(basis, cv2.COLOR_BGR2RGB)
line_start_coords = [(0, i) for i in range(126, 252, 2)] + [(i, 251) for i in range(252, 2)] + [(251, i) for i in range(251, 125, -2)]

cap = cv2.VideoCapture('test_imgs/a.mp4')
if not cap.isOpened():
    exit(1)

all_lengths = []

while True:
    ret, img = cap.read()
    if not ret:
        print("bye bye")
        break

    frame = cv2.resize(img, (256, 256))
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    depth_map = throw_into_estimator(rgb_frame)

    # plt.imshow(depth_map)
    # plt.show()

    depth_map = np.log10(depth_map + 0.0000001)
    depth_map *= 256 / depth_map.max()
    depth_map = cv2.convertScaleAbs(depth_map)

    # # Sobel edge detection
    # # operators
    # sobelx = cv2.Sobel(depth_map, cv2.CV_64F, 1, 0, ksize=3)
    # sobely = cv2.Sobel(depth_map, cv2.CV_64F, 0, 1, ksize=3)

    # gradient_magnitude = cv2.magnitude(sobelx, sobely)
    # gradient_magnitude = cv2.convertScaleAbs(gradient_magnitude)    # Convert to uint8

    # Canny edge detection
    # mr incdedibrle
    # edges = cv2.Canny(depth_map, 100, 200)

    # lines = cv2.HoughLinesP(edges, 1, np.pi/180, 10, None, 15, 5)
    # print(len(lines))
    # for line in lines if lines.any() else []:
    #     cv2.line(frame, line[0][:2], line[0][2:], (0,0,255), 1)

    # cv2.imshow('edgy', edges)

    JUMP_THRESHOLD = 50
    LEEWAY = 3
    
    lengths = []

    for start in line_start_coords:
        backlog = []
        for i, pt in enumerate(np.linspace(start, (126, 126), int(np.linalg.norm((start, (126, 126)))))):
            dist = depth_map[int(pt[1])][int(pt[0])]
            if len(backlog):
                if abs(backlog[-1] - dist) > JUMP_THRESHOLD:
                    break
                if sum(backlog)/len(backlog) > dist - LEEWAY:
                    break
            backlog.insert(dist, 0)
            if len(backlog) > 5:
                del backlog[5]
        lengths.append(i)
    # print(sorted(lengths))
    all_lengths.append(lengths)

    cv2.imshow('map', depth_map)
    cv2.imshow('real', frame)

    if cv2.waitKey(1) != -1: break

cap.release()    
cv2.destroyAllWindows()

fig, ax = plt.subplots()
scat = ax.scatter(zip(range(len(all_lengths[0])), all_lengths[0]))
def update(frame):
    scat.set_offsets(zip(range(len(all_lengths[0])), all_lengths[frame]))
    return scat

ani = anim.FuncAnimation(fig=fig, func=update, frames=40, interval=100/3)
plt.show()