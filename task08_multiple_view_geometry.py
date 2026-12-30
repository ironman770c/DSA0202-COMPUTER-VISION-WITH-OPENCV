from pathlib import Path
import sys,cv2,numpy as np
out=Path("outputs_task08"); out.mkdir(exist_ok=True)
def sample(shift):
 im=np.full((480,640,3),185,np.uint8); cv2.rectangle(im,(120+shift,70),(480+shift,420),(110,120,135),-1)
 for y in range(100,400,45):
  for x in range(150+shift,460+shift,45): cv2.rectangle(im,(x,y),(x+20,y+22),(225,225,190),-1)
 return im
def main():
 ims=[]
 for p in sys.argv[1:4]:
  im=cv2.imread(p)
  if im is not None: ims.append(im)
 if len(ims)<2: ims=[sample(0),sample(12),sample(24)]
 orb=cv2.ORB_create(1500); kp=[]; des=[]
 for im in ims:
  k,d=orb.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),None); kp.append(k); des.append(d)
 bf=cv2.BFMatcher(cv2.NORM_HAMMING)
 for j in range(1,len(ims)):
  if des[0] is None or des[j] is None: continue
  pairs=bf.knnMatch(des[0],des[j],k=2); good=[m for m,n in pairs if m.distance<.75*n.distance]
  cv2.imwrite(str(out/f"matches_{j}.png"),cv2.drawMatches(ims[0],kp[0],ims[j],kp[j],good[:100],None,flags=2))
  if len(good)>=8:
   p1=np.float32([kp[0][m.queryIdx].pt for m in good]); p2=np.float32([kp[j][m.trainIdx].pt for m in good])
   F,mask=cv2.findFundamentalMat(p1,p2,cv2.FM_RANSAC,1.5,.99)
   print("Pair",j+1,"matches",len(good),"inliers",int(mask.sum()) if mask is not None else 0,"F=",F)
  else: print("Pair",j+1,"insufficient matches:",len(good))
 print("Feature match images saved to",out,". F alone does not yield metric 3D.")
if __name__=="__main__": main()
