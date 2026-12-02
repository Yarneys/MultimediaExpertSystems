import cv2

'''
FramePreprocessor, resize a frame and turn it into a tensor. ultralytics already does its own
resizing/normalizing when you hand it a frame, so the detectors use the raw frame, but the design
lists a preprocessing module and this is handy if you ever want a plain RGB tensor to work with.
'''


class FramePreprocessor:
    def __init__(self, size=640):
        self.size = size

    def resize(self, frame):
        return cv2.resize(frame, (self.size, self.size))

    def to_tensor(self, frame):
        import torch
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
