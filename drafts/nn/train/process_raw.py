import cv2, glob
import numpy as np
import tensorflow as tf

interpreter = tf.lite.Interpreter(model_path="../../hellonearth/assets/depth_anything_v2.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def throw_into_estimator(image):
    input_tensor = image.astype(np.float32) / 255.
    input_tensor = np.expand_dims(input_tensor, axis=0)
    interpreter.set_tensor(input_details[0]['index'], input_tensor)
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index'])[0]

global_fn = 0

for fn in glob.glob('a*.mp4'):
    cap = cv2.VideoCapture(fn)
    if not cap.isOpened():
        continue

    while True:
        global_fn += 1
        ret, img = cap.read()
        if not ret:
            print("bye bye")
            break
        if global_fn % 4:
            continue

        frame = cv2.resize(img, (256, 256))
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        depth_map = throw_into_estimator(rgb_frame)
        depth_map = np.log10(depth_map + 0.0000001)
        depth_map *= 256 / depth_map.max()
        depth_map = cv2.convertScaleAbs(depth_map)
        depth_map = cv2.resize(depth_map, (96, 96))

        cv2.imwrite('%d.png' %(global_fn//4), depth_map)
        print(global_fn//4, end="\r")