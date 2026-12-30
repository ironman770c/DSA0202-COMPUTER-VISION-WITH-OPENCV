from pathlib import Path
import sys, cv2, numpy as np
out=Path("outputs_task01"); out.mkdir(exist_ok=True)
def sample(seed):
 r=np.random.default_rng(seed); a=np.full((480,640,3),(175,205,225),np.uint8)
 cv2.rectangle(a,(0,280),(640,480),(70,70,70),-1); cv2.rectangle(a,(40,80),(220,280),(120,130,145),-1)
 cv2.rectangle(a,(270,120),(450,280),(140,145,155),-1); cv2.rectangle(a,(270,315),(370,385),(20,80,180),-1)
 for x in range(55,190,35): cv2.rectangle(a,(x,110),(x+18,150),(220,220,150),-1)
 return np.clip(a.astype(np.int16)+r.normal(0,9,a.shape),0,255).astype(np.uint8)
def main():
 folder=Path(sys.argv[1]) if len(sys.argv)>1 else None
 files=sorted([p for p in folder.iterdir() if p.suffix.lower() in (".jpg",".png",".jpeg")])[:5] if folder and folder.exists() else []
 ims=[cv2.imread(str(p)) for p in files]; ims=[x for x in ims if x is not None]
 while len(ims)<5: ims.append(sample(len(ims)+1))
 for i,im in enumerate(ims,1):
  im=cv2.resize(im,(640,480)); gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
  den=cv2.GaussianBlur(im,(5,5),0); lab=cv2.cvtColor(den,cv2.COLOR_BGR2LAB); l,a,b=cv2.split(lab)
  l=cv2.createCLAHE(2.0,(8,8)).apply(l); enh=cv2.cvtColor(cv2.merge((l,a,b)),cv2.COLOR_LAB2BGR)
  edges=cv2.Canny(cv2.cvtColor(enh,cv2.COLOR_BGR2GRAY),70,150)
  kp,_=cv2.ORB_create(300).detectAndCompute(gray,None); feat=cv2.drawKeypoints(enh,kp,None,color=(0,255,0))
  contours,_=cv2.findContours(edges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); seg=enh.copy()
  for c in contours:
   if cv2.contourArea(c)>120: cv2.drawContours(seg,[c],-1,(0,0,255),2)
  for n,x in [("original",im),("enhanced",enh),("edges",edges),("features",feat),("segmented",seg)]: cv2.imwrite(str(out/f"scene{i}_{n}.png"),x)
  print(f"Scene {i}: ORB keypoints={len(kp)}")
 print("Outputs:",out)
if __name__=="__main__": main()
