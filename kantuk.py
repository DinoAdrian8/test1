
from scipy.spatial import distance as dist
from imutils import face_utils
from threading import Thread
from picamera2 import Picamera2
import numpy as np
import dlib
import cv2
import os

EYE_AR_THRESH = 0.30
EYE_AR_CONSEC_FRAMES = 30
YAWN_THRESH = 20

alarm_status = False
alarm_status2 = False
saying = False
COUNTER = 0

def alarm(msg):
    global alarm_status, alarm_status2, saying
    while alarm_status:
        os.system(f'espeak "{msg}"')
    if alarm_status2:
        saying = True
        os.system(f'espeak "{msg}"')
        saying = False

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A+B)/(2.0*C)

def final_ear(shape):
    (lStart,lEnd)=face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart,rEnd)=face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
    leftEye=shape[lStart:lEnd]
    rightEye=shape[rStart:rEnd]
    ear=(eye_aspect_ratio(leftEye)+eye_aspect_ratio(rightEye))/2.0
    return ear,leftEye,rightEye

def lip_distance(shape):
    top=np.concatenate((shape[50:53],shape[61:64]))
    low=np.concatenate((shape[56:59],shape[65:68]))
    return abs(np.mean(top,axis=0)[1]-np.mean(low,axis=0)[1])

predictor=dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
detector=dlib.get_frontal_face_detector()

picam2=Picamera2()
cfg=picam2.create_preview_configuration(main={"size":(640,480),"format":"RGB888"})
picam2.configure(cfg)
picam2.start()

try:
    while True:
        frame=picam2.capture_array()
        frame=cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        rects=detector(gray,0)
        for rect in rects:
            shape=face_utils.shape_to_np(predictor(gray,rect))
            ear,leftEye,rightEye=final_ear(shape)
            distance=lip_distance(shape)

            cv2.drawContours(frame,[cv2.convexHull(leftEye)],-1,(0,255,0),1)
            cv2.drawContours(frame,[cv2.convexHull(rightEye)],-1,(0,255,0),1)
            cv2.drawContours(frame,[shape[48:60]],-1,(0,255,0),1)

            global COUNTER
            if ear<EYE_AR_THRESH:
                COUNTER+=1
                if COUNTER>=EYE_AR_CONSEC_FRAMES:
                    if not alarm_status:
                        alarm_status=True
                        Thread(target=alarm,args=("wake up sir",),daemon=True).start()
                    cv2.putText(frame,"DROWSINESS ALERT!",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
            else:
                COUNTER=0
                alarm_status=False

            if distance>YAWN_THRESH:
                cv2.putText(frame,"YAWN ALERT!",(10,60),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
                if not alarm_status2 and not saying:
                    alarm_status2=True
                    Thread(target=alarm,args=("take some fresh air sir",),daemon=True).start()
            else:
                alarm_status2=False

            cv2.putText(frame,f"EAR: {ear:.2f}",(420,30),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
            cv2.putText(frame,f"YAWN: {distance:.2f}",(420,60),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)

        cv2.imshow("Drowsiness Detection",frame)
        if cv2.waitKey(1)&0xFF==ord("q"):
            break
finally:
    picam2.stop()
    cv2.destroyAllWindows()
