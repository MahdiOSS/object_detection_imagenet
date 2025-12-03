import time

from keras.applications import MobileNetV2
from PIL import Image
import numpy as np
from keras.src.applications.efficientnet_v2 import EfficientNetV2M
from keras.src.applications.mobilenet_v3 import MobileNetV3, MobileNetV3Large
from keras.src.applications.vgg16 import VGG16
from tensorflow.keras.utils import img_to_array
from keras.src.applications.xception import preprocess_input
from keras.applications.imagenet_utils import decode_predictions
from matplotlib import pyplot as plt
import cv2


import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # غیرفعال کردن لاگ‌های غیرضروری
os.environ['OMP_NUM_THREADS'] = str(os.cpu_count())
os.environ['KMP_BLOCKTIME'] = '1'
os.environ['KMP_SETTINGS'] = '1'
os.environ['KMP_AFFINITY'] = 'granularity=fine,verbose,compact,1,0'

import tensorflow as tf

# تنظیمات TensorFlow
tf.config.optimizer.set_jit(True)
tf.config.threading.set_intra_op_parallelism_threads(os.cpu_count())
tf.config.threading.set_inter_op_parallelism_threads(6)  # معمولاً ۲ کافی است


model = MobileNetV2(weights='imagenet')


def predict_img(pic):
    pic = img_to_array(pic)
    pic = np.expand_dims(pic, axis=0)
    pic = preprocess_input(pic)
    result = model.predict(pic)
    result = decode_predictions(result,top=1)
    return result


cap = cv2.VideoCapture(0)
cap.open(0)

while True:
    ret, frame = cap.read()
    frameR = cv2.resize(frame, (224, 224))
    prediction = predict_img(frameR[...,::-1])
    # print(prediction)
    font = cv2.FONT_HERSHEY_SIMPLEX
    bottomLeftCornerOfText = (150, 40)
    fontScale = 1
    fontColor = (255, 255, 255)
    thickness = 2
    lineType = 2
    # print(prediction[0][0])
    cv2.putText(frame, str(prediction[0][0][1]) + "  %"+ str(round(prediction[0][0][2] * 100)),
            bottomLeftCornerOfText,
            font,
            fontScale,
            fontColor,
            thickness,
            lineType)
    cv2.imshow('Object Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
     break
cap.release()
cv2.destroyAllWindows()
