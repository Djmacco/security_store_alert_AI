"""
SafeStore AI — Webcam Data Collector
Records pose sequences for LSTM training.

Controls:
  N = Normal Activity       S = Surrender Pose
  T = Threatening Aggressor R = Robbery In Progress
  W = Weapon Pointed        Q = Quit

Usage: python utils/collect_data.py
"""
import cv2, numpy as np, os, time, urllib.request
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

BASE_DIR   = os.path.join(os.path.dirname(__file__),"..")
SEQ_DIR    = os.path.join(BASE_DIR,"data","sequences")
MODEL_PATH = os.path.join(BASE_DIR,"models","pose_landmarker_lite.task")
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
SEQ_LEN=20; FPS=15

CLASSES={
    "n":("normal_activity","Normal Activity",(0,220,0),
         ["Walk naturally","Serve customer","Count money normally"]),
    "s":("surrender_pose","Surrender Pose",(0,0,255),
         ["Raise BOTH hands HIGH above head","Back against wall hands up","Kneel hands up"]),
    "t":("threatening_aggressor","Threatening Aggressor",(0,80,255),
         ["Point forcefully at camera","Walk aggressively forward","Grab toward camera"]),
    "r":("robbery_in_progress","Robbery In Progress",(0,0,200),
         ["With friend: one threatens one surrenders","Full robbery scene together"]),
    "w":("weapon_pointed","Weapon Pointed",(0,0,255),
         ["Point phone/bottle at camera","Hold object aimed at person"]),
}

def download_model():
    if os.path.exists(MODEL_PATH): return
    os.makedirs(os.path.dirname(MODEL_PATH),exist_ok=True)
    print("[DOWNLOAD] Pose model (~5MB)...")
    urllib.request.urlretrieve(MODEL_URL,MODEL_PATH); print("  ✅ Done!")

def create_lm():
    os.environ["MEDIAPIPE_DISABLE_GPU"]="1"
    opts=PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH,
                                          delegate=mp_tasks.BaseOptions.Delegate.CPU),
        running_mode=VisionTaskRunningMode.IMAGE,num_poses=1,
        min_pose_detection_confidence=0.5,min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,output_segmentation_masks=False)
    return PoseLandmarker.create_from_options(opts)

def get_kp(frame,lm):
    try:
        small=cv2.resize(frame,(256,256))
        rgb=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)
        mp_img=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
        res=lm.detect(mp_img)
        if res.pose_landmarks and len(res.pose_landmarks)>0:
            return np.array([[p.x,p.y,p.visibility] for p in res.pose_landmarks[0]]).flatten()
    except: pass
    return np.zeros(99)

def draw_dots(frame,lm):
    try:
        small=cv2.resize(frame,(256,256)); rgb=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)
        mp_img=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
        res=lm.detect(mp_img)
        if res.pose_landmarks and len(res.pose_landmarks)>0:
            h,w=frame.shape[:2]
            for p in res.pose_landmarks[0]:
                cv2.circle(frame,(int(p.x*w),int(p.y*h)),4,(0,255,100),-1)
    except: pass
    return frame

def record(cap,lm,folder,label,color,instructions):
    print(f"\n[REC] {label}")
    for inst in instructions: print(f"  → {inst}")
    for i in [3,2,1]: print(f"  {i}..."); time.sleep(1)
    print("  GO!")
    seq=[]
    while len(seq)<SEQ_LEN:
        ret,frame=cap.read()
        if not ret: break
        frame=draw_dots(frame,lm); seq.append(get_kp(frame,lm))
        p=int(len(seq)/SEQ_LEN*40); bar="█"*p+"░"*(40-p)
        cv2.putText(frame,f"[{bar}] {len(seq)}/{SEQ_LEN}",(10,35),cv2.FONT_HERSHEY_SIMPLEX,0.55,color,2)
        cv2.putText(frame,f"Recording: {label}",(10,65),cv2.FONT_HERSHEY_SIMPLEX,0.7,color,2)
        cv2.putText(frame,instructions[len(seq)%len(instructions)],(10,95),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,255),1)
        cv2.imshow("SafeStore AI — Data Collector",frame); cv2.waitKey(1000//FPS)
    os.makedirs(folder,exist_ok=True)
    n=len([f for f in os.listdir(folder) if f.endswith(".npy")])
    path=os.path.join(folder,f"seq_{n+1:04d}.npy")
    np.save(path,np.array(seq,dtype=np.float32))
    print(f"  ✅ Saved: {path}")

def main():
    download_model()
    cap=cv2.VideoCapture(0,cv2.CAP_DSHOW)
    if not cap.isOpened(): cap=cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    lm=create_lm()
    print("\n"+"="*60+"\n  SafeStore AI — Robbery Detection Data Collector\n"+"="*60)
    for key,(folder,label,color,_) in CLASSES.items():
        path=os.path.join(SEQ_DIR,folder)
        count=len([f for f in os.listdir(path) if f.endswith(".npy")]) if os.path.exists(path) else 0
        print(f"  [{key.upper()}] {label:25s} {count}/40")
    print("  [Q] Quit\n  Recommended: 40 sequences per class\n"+"="*60+"\n")
    while True:
        ret,frame=cap.read()
        if not ret: break
        frame=draw_dots(frame,lm)
        y=30
        for key,(folder,label,color,_) in CLASSES.items():
            path=os.path.join(SEQ_DIR,folder)
            count=len([f for f in os.listdir(path) if f.endswith(".npy")]) if os.path.exists(path) else 0
            cv2.putText(frame,f"[{key.upper()}] {label}: {count}/40",(10,y),cv2.FONT_HERSHEY_SIMPLEX,0.50,color,1)
            y+=22
        cv2.putText(frame,"Press key to record | Q to quit",(10,y+5),cv2.FONT_HERSHEY_SIMPLEX,0.45,(160,160,160),1)
        cv2.imshow("SafeStore AI — Data Collector",frame)
        key=cv2.waitKey(1)&0xFF
        if key==ord("q"): break
        elif chr(key).lower() in CLASSES:
            folder,label,color,instructions=CLASSES[chr(key).lower()]
            record(cap,lm,os.path.join(SEQ_DIR,folder),label,color,instructions)
    cap.release(); lm.close(); cv2.destroyAllWindows()
    print("\n[DONE] Summary:")
    for _,(folder,label,_,__) in CLASSES.items():
        path=os.path.join(SEQ_DIR,folder)
        count=len([f for f in os.listdir(path) if f.endswith(".npy")]) if os.path.exists(path) else 0
        print(f"  {label:25s}: {count} {'✅' if count>=20 else '⚠️ need more'}")

if __name__=="__main__": main()
