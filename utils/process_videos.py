"""
SafeStore AI — Video to Sequence Processor

DROP VIDEOS INTO:
  data/videos/normal_activity/       ← peaceful store activity
  data/videos/surrender_pose/        ← hands up videos
  data/videos/threatening_aggressor/ ← criminal forcing someone
  data/videos/robbery_in_progress/   ← full robbery scene
  data/videos/weapon_pointed/        ← weapon aimed at person

Supports: .avi .mpg .mp4 .mov .mkv .wmv
Output goes to: data/sequences/<class>/

Usage: python utils/process_videos.py
"""
import cv2, numpy as np, os, urllib.request
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from tqdm import tqdm

BASE_DIR  = os.path.join(os.path.dirname(__file__),"..")
VID_DIR   = os.path.join(BASE_DIR,"data","videos")
SEQ_DIR   = os.path.join(BASE_DIR,"data","sequences")
MODEL_PATH= os.path.join(BASE_DIR,"models","pose_landmarker_lite.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
SEQ_LEN=20; STEP=8
EXTS=(".avi",".mpg",".mpeg",".mp4",".mov",".mkv",".wmv",
      ".AVI",".MPG",".MP4",".MOV",".MKV",".WMV")
CLASSES=["normal_activity","surrender_pose","threatening_aggressor",
         "robbery_in_progress","weapon_pointed"]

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
        min_pose_detection_confidence=0.3,min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3,output_segmentation_masks=False)
    return PoseLandmarker.create_from_options(opts)

def get_kp(frame,lm):
    try:
        small=cv2.resize(frame,(256,256)); rgb=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)
        mp_img=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
        res=lm.detect(mp_img)
        if res.pose_landmarks and len(res.pose_landmarks)>0:
            return np.array([[p.x,p.y,p.visibility] for p in res.pose_landmarks[0]]).flatten()
    except: pass
    return np.zeros(99)

def process_video(path,out_folder,lm):
    cap=cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"    ⚠️  Cannot open: {os.path.basename(path)}"); return 0
    fps_v=cap.get(cv2.CAP_PROP_FPS) or 30
    all_kp=[]; idx=0
    while True:
        ret,frame=cap.read()
        if not ret: break
        if fps_v>20 and idx%2!=0: idx+=1; continue
        all_kp.append(get_kp(frame,lm)); idx+=1
    cap.release()
    if len(all_kp)<SEQ_LEN:
        print(f"    ⚠️  Too short ({len(all_kp)} frames): {os.path.basename(path)}"); return 0
    stacked=np.array(all_kp); non_zero=np.count_nonzero(stacked.sum(axis=1))
    if 1.0-non_zero/len(all_kp)>0.85:
        print(f"    ⚠️  No person detected: {os.path.basename(path)}")
    os.makedirs(out_folder,exist_ok=True)
    existing=len([f for f in os.listdir(out_folder) if f.endswith(".npy")])
    count=0
    for start in range(0,len(all_kp)-SEQ_LEN+1,STEP):
        seq=np.array(all_kp[start:start+SEQ_LEN],dtype=np.float32)
        np.save(os.path.join(out_folder,f"seq_{existing+count+1:04d}.npy"),seq)
        count+=1
    return count

def main():
    print("\n"+"="*60+"\n  SafeStore AI — Video Processor\n  Supports: .avi .mpg .mp4 .mov .mkv .wmv\n"+"="*60)
    download_model()
    print("\n[LANDMARKER] Creating pose detector...")
    lm=create_lm(); print("  ✅ Ready!\n")
    grand=0
    for cls in CLASSES:
        vf=os.path.join(VID_DIR,cls); sf=os.path.join(SEQ_DIR,cls)
        if not os.path.exists(vf):
            print(f"[SKIP] {vf}"); continue
        videos=[f for f in os.listdir(vf) if f.endswith(EXTS)]
        if not videos:
            print(f"[SKIP] No videos in: {vf}"); continue
        print(f"[CLASS] {cls.upper()} — {len(videos)} videos")
        total=0
        for v in tqdm(videos,desc=f"  {cls}",leave=False):
            n=process_video(os.path.join(vf,v),sf,lm)
            if n>0: print(f"    ✅ {v:35s} → {n} sequences")
            total+=n
        existing=len([f for f in os.listdir(sf) if f.endswith(".npy")]) if os.path.exists(sf) else 0
        print(f"  Subtotal: {total} new  ({existing} total)\n")
        grand+=total
    lm.close()
    print("="*60+"\n  SUMMARY\n"+"="*60)
    for cls in CLASSES:
        folder=os.path.join(SEQ_DIR,cls)
        count=len([f for f in os.listdir(folder) if f.endswith(".npy")]) if os.path.exists(folder) else 0
        status="✅" if count>=30 else "⚠️ " if count>0 else "❌"
        print(f"  {status} {cls:25s}: {count:4d} sequences")
    print(f"\n  Total new sequences: {grand}\n  Next: python train.py\n"+"="*60+"\n")

if __name__=="__main__": main()
