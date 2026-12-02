import cv2

'''
VideoSource hides where the frames come from so the rest of the pipeline doesnt care. open()
looks at what you passed and decides: a number is a webcam, an image extension is a still image,
anything else is treated as a video file.
'''

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


class VideoSource:
    def __init__(self, source):
        self.source = source
        self.cap = None
        self.is_image = False
        self.image = None
        self.sent = False       # a still image only gets handed back once
        self.fps = 30.0

    def open(self):
        src = self.source
        if isinstance(src, str) and src.isdigit():
            src = int(src)

        if isinstance(src, str) and src.lower().endswith(IMAGE_EXTS):
            self.is_image = True
            self.image = cv2.imread(src)
            if self.image is None:
                raise IOError("could not read image " + src)
            return

        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise IOError("could not open video source " + str(src))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if fps and fps > 0:
            self.fps = fps

    def read_frame(self):
        if self.is_image:
            if self.sent:
                return False, None
            self.sent = True
            return True, self.image.copy()
        return self.cap.read()

    def release(self):
        if self.cap is not None:
            self.cap.release()
