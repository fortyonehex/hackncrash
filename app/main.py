import threading
import time
import numpy as np
import cv2
try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter
from flask import Flask

from kivy.app import App
from kivy.clock import Clock
from kivy.graphics.texture import Texture
from kivy.uix.screenmanager import ScreenManager, Screen
from kivy.lang import Builder
from kivy.properties import DictProperty
from kivy.utils import platform

# Request permissions for Android
if platform == 'android':
    from android.permissions import request_permissions, Permission
    request_permissions([Permission.CAMERA, Permission.WRITE_EXTERNAL_STORAGE, Permission.READ_EXTERNAL_STORAGE])

# --- CONFIGURATION & GLOBAL STATE ---
STATE = {
    "flag": 0,
    "camera_index": 0,
    "last_frame": None,     # Original BGR Frame
    "last_depth": None,     # Depth map for GUI
    "running": True,
    "processing": True      # Now defaults to True for live feed
}

# --- THREAD 1: THE VISION ENGINE ---
class VisionThread(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.depth_int = None
        self.depth_inp = None
        self.depth_out = None
        self.class_int = None
        self.class_inp = None
        self.class_out = None

    def load_model(self):
        try:
            # Load Depth Anything model
            self.depth_int = Interpreter(model_path="assets/depth_anything_v2.tflite")
            self.depth_int.allocate_tensors()
            self.depth_inp = self.depth_int.get_input_details()
            self.depth_out = self.depth_int.get_output_details()

            # Load CNN Classification model
            self.class_int = Interpreter(model_path="assets/vww_96_grayscale_quantized.tflite")
            self.class_int.allocate_tensors()
            self.class_inp = self.class_int.get_input_details()
            self.class_out = self.class_int.get_output_details()
            print("Models loaded successfully")
        except Exception as e:
            print(f"Model Load Error: {e}")
            
    def run(self):
        self.load_model()
        
        # Initialize Camera (Index 0 is usually the back camera on phones)
        cap = cv2.VideoCapture(int(STATE["camera_index"]))
        
        # Set resolution to lower for performance if needed
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        while STATE["running"]:
            if not STATE["processing"]:
                time.sleep(0.5)
                continue

            ret, frame = cap.read()
            if not ret:
                # If camera fails, try to re-initialize
                cap.release()
                time.sleep(1)
                cap = cv2.VideoCapture(int(STATE["camera_index"]))
                continue

            # 1. Pre-processing
            # Convert BGR to RGB for the model
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Prepare frame for GUI Display (256x256 as per your original logic)
            display_frame = cv2.resize(rgb_frame, (256, 256))
            STATE["last_frame"] = display_frame 
            
            # Prepare input tensor
            input_tensor = display_frame.astype(np.float32) / 255.0
            input_tensor = np.expand_dims(input_tensor, axis=0)

            # 2. TFLite Inference (Depth)
            try:
                self.depth_int.set_tensor(self.depth_inp[0]['index'], input_tensor)
                self.depth_int.invoke()
                depth_map = self.depth_int.get_tensor(self.depth_out[0]['index'])[0]

                # Normalization
                depth_map = np.log10(depth_map + 0.00001)
                depth_map /= (depth_map.max() + 1e-8)
                STATE["last_depth"] = depth_map
                
                # 3. CNN classifier
                depth_for_class = cv2.resize(depth_map, (96, 96)).astype('float32')
                depth_for_class = np.expand_dims(depth_for_class, axis=(0,3))

                self.class_int.set_tensor(self.class_inp[0]['index'], depth_for_class)
                self.class_int.invoke()
                preds = self.class_int.get_tensor(self.class_out[0]['index'])[0]
                STATE['flag'] = np.argmax(preds) + 1
            except Exception as e:
                print(f"Inference Error: {e}")

            # CPU optimization
            time.sleep(0.01)

        cap.release()

# --- THREAD 2: WEB SERVER ---
flask_app = Flask(__name__)

@flask_app.route('/')
def index():
    return str(STATE["flag"])

def run_flask():
    try:
        flask_app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
    except Exception as e:
        print(f"Flask Error: {e}")

# --- THREAD 3: GUI (KIVY) ---
Builder.load_string('''
<RootSM>:
    DisplayScreen:
    SettingsScreen:

<DisplayScreen>:
    name: 'display'
    BoxLayout:
        orientation: 'vertical'
        BoxLayout:
            Image:
                id: img_raw
                allow_stretch: True
            Image:
                id: img_depth
                allow_stretch: True
        Label:
            size_hint_y: 0.1
            text: "Live Camera Feed | Status: " + str(app.app_state['flag'])
            font_size: '18sp'
        BoxLayout:
            size_hint_y: 0.15
            padding: 10
            spacing: 10
            Button:
                text: "Toggle Processing"
                on_release: app.toggle_processing()
            Button:
                text: "Settings"
                on_release: root.manager.current = 'settings'

<SettingsScreen>:
    name: 'settings'
    BoxLayout:
        orientation: 'vertical'
        padding: 20
        spacing: 10
        Label: 
            text: "Camera Settings"
            font_size: '24sp'
            size_hint_y: 0.2
        GridLayout:
            cols: 2
            row_default_height: 40
            Label: 
                text: "Camera Index (0=Back, 1=Front):"
            TextInput:
                text: str(app.app_state['camera_index'])
                multiline: False
                on_text_validate: app.update_val('camera_index', self.text)
        Widget: # Spacer
        Button:
            text: "Save & Back"
            size_hint_y: 0.2
            on_release: root.manager.current = 'display'
''')

class DisplayScreen(Screen): pass
class SettingsScreen(Screen): pass
class RootSM(ScreenManager): pass

class TableDetectorApp(App):
    app_state = DictProperty(STATE)

    def build(self):
        self.v_thread = VisionThread()
        self.v_thread.start()
        
        self.f_thread = threading.Thread(target=run_flask)
        self.f_thread.start()
        
        Clock.schedule_interval(self.update_ui, 1.0/30.0)
        return RootSM()

    def toggle_processing(self):
        STATE["processing"] = not STATE["processing"]
        self.app_state["processing"] = STATE["processing"]

    def update_val(self, key, val):
        try:
            STATE[key] = int(val)
            self.app_state[key] = int(val)
        except: pass

    def update_ui(self, dt):
        # Sync state for UI labels
        self.app_state["flag"] = STATE["flag"]
        
        if self.root.current == 'display':
            # Update Raw Frame
            if STATE["last_frame"] is not None:
                # Get the frame which is already 256x256 RGB
                frame = STATE["last_frame"]
                buf = frame.tobytes()
                texture = Texture.create(size=(frame.shape[1], frame.shape[0]), colorfmt='rgb')
                texture.blit_buffer(buf, colorfmt='rgb', bufferfmt='ubyte')
                texture.flip_vertical()
                self.root.get_screen('display').ids.img_raw.texture = texture
            
            # Update Depth Map
            if STATE["last_depth"] is not None:
                depth = STATE["last_depth"]
                # Convert depth (0.0-1.0) to 8-bit grayscale
                depth_norm = (depth * 255).astype(np.uint8)
                depth_rgb = cv2.cvtColor(depth_norm, cv2.COLOR_GRAY2RGB)
                buf = depth_rgb.tobytes()
                texture = Texture.create(size=(depth_rgb.shape[1], depth_rgb.shape[0]), colorfmt='rgb')
                texture.blit_buffer(buf, colorfmt='rgb', bufferfmt='ubyte')
                texture.flip_vertical()
                self.root.get_screen('display').ids.img_depth.texture = texture

    def on_stop(self):
        STATE["running"] = False
        STATE["processing"] = False

if __name__ == '__main__':
    TableDetectorApp().run()