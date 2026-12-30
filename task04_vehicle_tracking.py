from pathlib import Path
import cv2,numpy as np
out=Path("outputs_task04"); out.mkdir(exist_ok=True)
def main():
 src=out/"synthetic_traffic.mp4"; w,h=640,360; wr=cv2.VideoWriter(str(src),cv2.VideoWriter_fourcc(*"mp4v"),20,(w,h))
 for t in range(100):
  f=np.full((h,w,3),(70,110,70),np.uint8); cv2.rectangle(f,(0,90),(w,290),(60,60,60),-1)
  for x,y,c in [(20+3*t,130,(0,0,220)),(500-2*t,230,(220,80,0)),(100+2*t,175,(0,180,220))]:
   x=x%700-50; cv2.rectangle(f,(x,y),(x+75,y+35),c,-1)
  wr.write(f)
 wr.release(); cap=cv2.VideoCapture(str(src)); bg=cv2.createBackgroundSubtractorMOG2(80,32,False)
 tracks={}; trails={}; nxt=1; writer=None; count=0
 while True:
  ok,frame=cap.read()
  if not ok: break
  count+=1; mask=bg.apply(frame); mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); mask=cv2.dilate(mask,None,iterations=2)
  cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); det=[]
  for c in cs:
   x,y,w,h=cv2.boundingRect(c)
   if w*h>450 and w>20 and h>12: det.append((x+w//2,y+h//2,(x,y,w,h)))
  new={}
  for cx,cy,box in det:
   best=None; dist=55
   for tid,(px,py) in tracks.items():
    d=np.hypot(cx-px,cy-py)
    if d<dist: best,dist=tid,d
   if best is None: best=nxt; nxt+=1
   new[best]=(cx,cy); trails.setdefault(best,[]).append((cx,cy))
   x,y,w,h=box; cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2); cv2.putText(frame,f"ID {best}",(x,y-6),0,.5,(0,255,0),1)
  tracks=new
  for pts in trails.values():
   if len(pts)>1: cv2.polylines(frame,[np.array(pts[-30:],np.int32)],False,(255,200,0),2)
  if writer is None: writer=cv2.VideoWriter(str(out/"tracked_traffic.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),20,(640,360))
  writer.write(frame)
  if count in (20,50,90): cv2.imwrite(str(out/f"frame_{count}.png"),frame)
 cap.release()
 if writer: writer.release()
 print("Frames:",count,"IDs created:",nxt-1,"Output:",out)
 print("No speed estimate: calibrated ground-plane scale is required.")
if __name__=="__main__": main()
