"""
SafeStore AI — LSTM Training
Trains on data/sequences/<class>/ folders.
Usage: python train.py
"""
import os,sys,numpy as np,torch,torch.nn as nn
from torch.utils.data import Dataset,DataLoader,random_split
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import classification_report
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0,os.path.dirname(__file__))
from models.violence_lstm import ViolenceLSTM,MODEL_PATH,SEQUENCE_LENGTH,INPUT_SIZE

EPOCHS=80; BATCH_SIZE=16; LR=1e-3
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
SEQ_DIR=os.path.join(os.path.dirname(__file__),"data","sequences")
ALL_CLS=["normal_activity","surrender_pose","threatening_aggressor","robbery_in_progress","weapon_pointed"]

print(f"\n[TRAIN] Device: {DEVICE}\n[TRAIN] Scanning...\n")
CLASS_DIRS=[]
for cls in ALL_CLS:
    folder=os.path.join(SEQ_DIR,cls)
    if os.path.exists(folder):
        n=len([f for f in os.listdir(folder) if f.endswith(".npy")])
        if n>=5: CLASS_DIRS.append(cls); print(f"  ✅ {cls:25s}: {n}")
        else: print(f"  ⚠️  {cls:25s}: {n} (need 5+, skip)")
    else: print(f"  ❌ {cls:25s}: missing")

if len(CLASS_DIRS)<2:
    print("\n[ERROR] Need 2+ classes. Run collect_data.py or process_videos.py"); sys.exit(1)

NUM_CLASSES=len(CLASS_DIRS)
LABELS=[c.replace("_"," ").title() for c in CLASS_DIRS]
print(f"\n[TRAIN] {NUM_CLASSES} classes: {LABELS}\n")


class PoseDataset(Dataset):
    def __init__(self):
        self.X,self.Y=[],[]
        skipped=0
        for idx,cls in enumerate(CLASS_DIRS):
            folder=os.path.join(SEQ_DIR,cls); loaded=0
            for f in sorted(os.listdir(folder)):
                if not f.endswith(".npy"): continue
                seq=np.load(os.path.join(folder,f))
                if seq.shape!=(SEQUENCE_LENGTH,INPUT_SIZE): skipped+=1; continue
                if (seq==0).mean()>0.85: skipped+=1; continue
                self.X.append(seq.astype(np.float32)); self.Y.append(idx); loaded+=1
            print(f"  Loaded {loaded:4d} from {cls}")
        if skipped: print(f"  Skipped {skipped} bad sequences")
        print(f"\n[DATA] Total: {len(self.X)}\n")
    def __len__(self): return len(self.X)
    def __getitem__(self,i):
        return torch.tensor(self.X[i]),torch.tensor(self.Y[i],dtype=torch.long)


def plot(ta,va,tl):
    fig,(a1,a2)=plt.subplots(1,2,figsize=(12,4))
    a1.plot(tl,color="red",label="Loss"); a1.set_title("Loss"); a1.legend()
    a2.plot(ta,color="blue",label="Train"); a2.plot(va,color="green",label="Val")
    a2.set_title("Accuracy"); a2.set_ylim(0,1); a2.legend()
    path=os.path.join(os.path.dirname(__file__),"logs","training.png")
    os.makedirs(os.path.dirname(path),exist_ok=True)
    plt.tight_layout(); plt.savefig(path,dpi=100); plt.close()
    print(f"[PLOT] {path}")


def train():
    ds=PoseDataset()
    if len(ds)==0:
        print("[ERROR] No valid sequences. Check data/sequences/ folders."); return
    val_sz=max(1,int(0.2*len(ds))); trn_sz=len(ds)-val_sz
    trn_ds,val_ds=random_split(ds,[trn_sz,val_sz])
    trn_ld=DataLoader(trn_ds,batch_size=BATCH_SIZE,shuffle=True)
    val_ld=DataLoader(val_ds,batch_size=BATCH_SIZE)
    print(f"[SPLIT] Train:{trn_sz}  Val:{val_sz}\n")
    model=ViolenceLSTM(num_classes=NUM_CLASSES).to(DEVICE)
    crit=nn.CrossEntropyLoss()
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
    sched=CosineAnnealingLR(opt,T_max=EPOCHS)
    best=0.0; ta,va,tl=[],[],[]; pat=0; PAT=20
    for epoch in range(1,EPOCHS+1):
        model.train(); ls,correct=0.0,0
        for x,y in tqdm(trn_ld,desc=f"Epoch {epoch:3d}/{EPOCHS}",leave=False):
            x,y=x.to(DEVICE),y.to(DEVICE); opt.zero_grad()
            out=model(x); loss=crit(out,y); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            ls+=loss.item(); correct+=(out.argmax(1)==y).sum().item()
        sched.step()
        model.eval(); vc,preds,trues=0,[],[]
        with torch.no_grad():
            for x,y in val_ld:
                x,y=x.to(DEVICE),y.to(DEVICE); p=model(x).argmax(1)
                vc+=(p==y).sum().item(); preds.extend(p.cpu().numpy()); trues.extend(y.cpu().numpy())
        t_acc=correct/trn_sz; v_acc=vc/val_sz; l=ls/max(len(trn_ld),1)
        ta.append(t_acc); va.append(v_acc); tl.append(l)
        print(f"Epoch {epoch:3d}/{EPOCHS} | Loss {l:.4f} | Train {t_acc:.2%} | Val {v_acc:.2%}")
        if v_acc>best:
            best=v_acc; pat=0
            os.makedirs(os.path.dirname(MODEL_PATH),exist_ok=True)
            torch.save(model.state_dict(),MODEL_PATH)
            print(f"  ✅ Best saved (val={v_acc:.2%})")
        else:
            pat+=1
            if pat>=PAT: print(f"\n[EARLY STOP] {PAT} epochs no improvement."); break
    print(f"\n{'='*55}\n  DONE — Best val accuracy: {best:.2%}\n{'='*55}")
    present=sorted(set(trues))
    print(classification_report(trues,preds,labels=present,
          target_names=[LABELS[i] for i in present],zero_division=0))
    plot(ta,va,tl); print("Next: python main.py")

if __name__=="__main__": train()
