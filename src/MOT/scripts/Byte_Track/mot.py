#!/usr/bin/env python3
import rospy
import cv2
from sensor_msgs.msg import CompressedImage
import numpy as np
from cv_bridge import CvBridge
from ultralytics import YOLO
from byte_track import BYTETracker

class TrackerArgs:
    def __init__(self):
        self.track_thresh = 0.6
        self.track_buffer = 30
        self.match_thresh = 0.8
        self.mot20 = False
        
        
class Yolo26Detector:
    def __init__(self):
        image_topic = "/image_jpeg/compressed"
        model_path = "/home/jwt/AIM_ws/src/MOT/scripts/yolo26s.pt"
        self.conf   = 0.10
        self.imgsz  = 640
        self.device = "cpu"  # "cpu" or "0"
        self.class_filter = {2}  # 사람만

        self.model = YOLO(model_path)
        self.bridge = CvBridge()

        # CompressedImage 구독
        self.sub = rospy.Subscriber(
            image_topic, CompressedImage, self.cb_image,
            queue_size=1, buff_size=2**27
        )

        args = TrackerArgs()
        self.tracker = BYTETracker(args,frame_rate=30)

        rospy.loginfo(f"Subscribed: {image_topic}")
        rospy.loginfo(f"Model: {model_path}, device={self.device}, conf={self.conf}, imgsz={self.imgsz}")
        
        '''
        self.pub_dbg = rospy.Publisher("/mot/debug_detector/compressed",CompressedImage,queue_size=1)
        self.pub_trk = rospy.Publisher("/mot/debug_tracker/compressed",CompressedImage,queue_size=1)
        '''
        
    def cb_image(self, msg: CompressedImage):
        #bgr로 변환
        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.model.predict(
            source=rgb,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False
        )[0]

        # --- draw boxes on a copy ---
        dbg = frame.copy()
        dbg_ob = frame.copy()
        dbg_trk = frame.copy()
        dets = []

        if results.boxes is not None:
            for b in results.boxes:
                cls_id = int(b.cls.item())
                score  = float(b.conf.item())

                if cls_id != 2:
                    continue

                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                fx1,fy1,fx2, fy2 = [float(v) for v in b.xyxy[0].tolist()]
                cv2.rectangle(dbg, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    dbg, f"id:{cls_id} {score:.2f}",
                    (x1, max(0, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                )
                cv2.rectangle(dbg_ob, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    dbg_ob, f"id:{cls_id} {score:.2f}",
                    (x1, max(0, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
                )
                dets.append([fx1, fy1, fx2, fy2, score])
                
        dets = np.asarray(dets, dtype=np.float32) if len(dets) else np.empty((0, 5), dtype=np.float32)
        
        img_h, img_w = frame.shape[:2]
        tracks = self.tracker.update(dets,(img_h, img_w),(self.imgsz, self.imgsz))  # tracks: [[x1,y1,x2,y2,track_id], ...]
        '''
        for p in predict:
            x1, y1, x2, y2, _ = p
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(dbg, (x1, y1), (x2, y2), (255, 100, 0), 2)
        '''  
        for t in tracks:
            x1, y1, x2, y2= map(int, t.tlbr)
            tid = int(t.track_id)
            x1, y1, x2, y2, tid = int(x1), int(y1), int(x2), int(y2), int(tid)

            cv2.rectangle(dbg_trk, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                dbg_trk, f"ID {tid}",
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
            )

        cv2.imshow('original', frame)
        #cv2.imshow('detector and predict', dbg)
        cv2.imshow('detector', dbg_ob)
        cv2.imshow("tracker", dbg_trk)
        
        '''
        # =============================
        # CompressedImage로 publish
        # =============================
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 100]

        # detector + predict 영상
        ok1, enc1 = cv2.imencode(".jpg", dbg, encode_param)
        if ok1:
            msg_dbg = CompressedImage()
            msg_dbg.header = msg.header  # 원본 타임스탬프 유지
            msg_dbg.format = "jpeg"
            msg_dbg.data = enc1.tobytes()
            self.pub_dbg.publish(msg_dbg)

        # tracker 영상
        ok2, enc2 = cv2.imencode(".jpg", dbg_trk, encode_param)
        if ok2:
            msg_trk = CompressedImage()
            msg_trk.header = msg.header
            msg_trk.format = "jpeg"
            msg_trk.data = enc2.tobytes()
            self.pub_trk.publish(msg_trk)
        
        '''
        cv2.waitKey(1)

if __name__ == "__main__":
    rospy.init_node("yolo26_detector")
    Yolo26Detector()
    rospy.spin()