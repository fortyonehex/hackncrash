import threading
import time
import numpy as np
import cv2
import tensorflow as tf
from flask import Flask

from kivy.app import App
from kivy.clock import Clock
from kivy.graphics.texture import Texture
from kivy.uix.screenmanager import ScreenManager, Screen
from kivy.lang import Builder
from kivy.properties import NumericProperty, ObjectProperty, DictProperty, StringProperty

# --- CONFIGURATION & GLOBAL STATE ---
STATE = {
    "flag": 0,             # 3: None, 1: Table, 2: Table + Objects
    "camera_index": 0,
    "min_points_threshold": 50,
    "last_frame": None,     # Original BGR Frame
    "last_depth": None,     # Depth map for GUI
    "running": True,
    "selected_file": "",
    "processing": False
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
            self.depth_int = tf.lite.Interpreter(model_path="assets/depth_anything_v2.tflite")
            self.depth_int.allocate_tensors()
            self.depth_inp = self.depth_int.get_input_details()
            self.depth_out = self.depth_int.get_output_details()

            # Load CNN Classification model
            self.class_int = tf.lite.Interpreter(model_path="assets/vww_96_grayscale_quantized.tflite")
            self.class_int.allocate_tensors()
            self.class_inp = self.class_int.get_input_details()
            self.class_out = self.class_int.get_output_details()
        except Exception as e:
            print(f"Model Load Error: {e}")
            
    def run(self):
        self.load_model()
        
        while STATE["running"]:
            if not STATE["selected_file"] or not STATE["processing"]:
                time.sleep(0.5)
                continue

            cap = cv2.VideoCapture(STATE["selected_file"])
            
            while cap.isOpened() and STATE["processing"]:
                STATE['flag'] = 0

                ret, frame = cap.read()
                if not ret:
                    break # End of video or file error

                # 1. Pre-processing (Convert BGR to RGB and resize)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                input_data = cv2.resize(rgb_frame, (256, 256))
                STATE["last_frame"] = input_data # Store for GUI
                
                input_tensor = input_data.astype(np.float32) / 255.0
                input_tensor = np.expand_dims(input_tensor, axis=0)

                # 2. TFLite Inference
                self.depth_int.set_tensor(self.depth_inp[0]['index'], input_tensor)
                self.depth_int.invoke()
                depth_map = self.depth_int.get_tensor(self.depth_out[0]['index'])[0]

                depth_map = np.log10(depth_map + 0.00001)
                depth_map /= depth_map.max()
                STATE["last_depth"] = depth_map
                
                depth_map = cv2.resize(depth_map, (96, 96)).astype('float32')
                depth_map = np.expand_dims(depth_map, axis=(0,3))
                # print(depth_map.shape)

                # 3. CNN classifier
                self.class_int.set_tensor(self.class_inp[0]['index'], depth_map)
                self.class_int.invoke()
                blah = self.class_int.get_tensor(self.class_out[0]['index'])[0]
                most_likely = np.argmax(blah) + 1
                STATE['flag'] = most_likely

                # Small sleep to prevent CPU exhaustion on Ubuntu
                time.sleep(0.05)

            cap.release()
            STATE["processing"] = False

# --- THREAD 2: WEB SERVER ---
flask_app = Flask(__name__)

@flask_app.route('/')
def index():
    return str(STATE["flag"])

def run_flask():
    try:
        # Port 80 requires sudo on Ubuntu
        flask_app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
    except Exception:
        print("mig")

# --- THREAD 3: GUI (KIVY) ---
Builder.load_string('''
<RootSM>:
    FileSelectScreen:
    DisplayScreen:
    SettingsScreen:

<FileSelectScreen>:
    name: 'file_select'
    BoxLayout:
        orientation: 'vertical'
        Label:
            text: "Select Video/Image for Analysis"
            size_hint_y: 0.1
        FileChooserIconView:
            id: file_chooser
            on_selection: app.set_file(self.selection)
        Button:
            text: "Start Analysis"
            size_hint_y: 0.1
            on_release: root.manager.current = 'display' if app.app_state['selected_file'] else 'file_select'

<DisplayScreen>:
    name: 'display'
    BoxLayout:
        orientation: 'vertical'
        BoxLayout:
            Image:
                id: img_raw
                source: ''
                canvas.before:
                    Color:
                        rgba: 1, 1, 1, 1
            Image:
                id: img_depth
                source: ''
        Label:
            size_hint_y: 0.1
            text: app.app_state['selected_file'] + "\\nStatus: " + str(app.app_state['flag'])
        BoxLayout:
            size_hint_y: 0.1
            Button:
                text: "Settings"
                on_release: root.manager.current = 'settings'
            Button:
                text: "Stop/Change File"
                on_release: 
                    app.stop_processing()
                    root.manager.current = 'file_select'

<SettingsScreen>:
    name: 'settings'
    BoxLayout:
        orientation: 'vertical'
        GridLayout:
            cols: 2
            Label: 
                text: "Camera Index:"
            TextInput:
                text: str(app.app_state['camera_index'])
                on_text: app.update_val('camera_index', self.text)
            Label:
                text: "DBSCAN Points Threshold:"
            TextInput:
                text: str(app.app_state['min_points_threshold'])
                on_text: app.update_val('min_points_threshold', self.text)
        Button:
            text: "Back"
            size_hint_y: 0.2
            on_release: root.manager.current = 'display'
''')

class FileSelectScreen(Screen): pass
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
        
        Clock.schedule_interval(self.update_ui, 1.0/20.0)
        return RootSM()

    def set_file(self, selection):
        if selection:
            STATE["selected_file"] = selection[0]
            STATE["processing"] = True
            self.app_state["selected_file"] = selection[0]

    def stop_processing(self):
        STATE["processing"] = False

    def update_val(self, key, val):
        try:
            STATE[key] = float(val)
        except: pass

    def update_ui(self, dt):
        self.app_state["flag"] = STATE["flag"]
        
        if self.root.current == 'display':
            # Update Raw Frame
            if STATE["last_frame"] is not None:
                buf = STATE["last_frame"].tobytes()
                texture = Texture.create(size=(256, 256), colorfmt='rgb')
                texture.blit_buffer(buf, colorfmt='rgb', bufferfmt='ubyte')
                texture.flip_vertical()
                self.root.get_screen('display').ids.img_raw.texture = texture
            
            # Update Depth Map
            if STATE["last_depth"] is not None:
                # Normalize depth map for visualization
                depth = STATE["last_depth"]
                depth_norm = ((depth - depth.min()) / (depth.max() - depth.min()) * 255).astype(np.uint8)
                depth_rgb = cv2.cvtColor(depth_norm, cv2.COLOR_GRAY2RGB)
                buf = depth_rgb.tobytes()
                texture = Texture.create(size=(252, 252), colorfmt='rgb')
                texture.blit_buffer(buf, colorfmt='rgb', bufferfmt='ubyte')
                texture.flip_vertical()
                self.root.get_screen('display').ids.img_depth.texture = texture

    def on_stop(self):
        STATE["running"] = False

if __name__ == '__main__':
    TableDetectorApp().run()