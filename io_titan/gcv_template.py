import os
import cv2

class GCVWorker:
    def __init__(self, width, height):
        os.chdir(os.path.dirname(__file__))
        self.gcvdata = bytearray([0x00])

    def __del__(self):
        del self.gcvdata

    def process(self, frame):
        return (frame, None)
