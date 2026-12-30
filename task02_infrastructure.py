from pathlib import Path
import sys,cv2,numpy as np
out=Path("outputs_task02"); out.mkdir(exist_ok=True)
def main():
 im=cv2.imread(sys.argv[1]) if len(sys.argv)>1 else np.full((480,640,3),150,np.uint8)
 if len(sys.argv)==1:
  cv2.rectangle(im,(0,300),(640,480),(75,75,75),-1); cv2.rectangle(im,(50,80),(590,300),(125,135,145),-1)
  cv2.line(im,(200,305),(260,390),(0,0,0),3); cv2.line(im,(260,390),(315,440),(0,0,0),2)
 if im is None: raise SystemExit("Input image unavailable")
 im=cv2.resize(im,(640,480)); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 smooth=cv2.GaussianBlur(g,(5,5),1.2); sharp=cv2.addWeighted(g,1.7,cv2.GaussianBlur(g,(0,0),3),-.7,0)
 edge=cv2.Canny(smooth,55,145); gx=cv2.Sobel(smooth,cv2.CV_32F,1,0); gy=cv2.Sobel(smooth,cv2.CV_32F,0,1)
 mag=cv2.convertScaleAbs(cv2.magnitude(gx,gy)); _,mask=cv2.threshold(mag,85,255,cv2.THRESH_BINARY)
 cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); ann=im.copy(); count=0
 for c in cs:
  if 15<cv2.contourArea(c)<2500:
   x,y,w,h=cv2.boundingRect(c); cv2.rectangle(ann,(x,y),(x+w,y+h),(0,0,255),2); count+=1
 hog=cv2.HOGDescriptor((64,128),(16,16),(8,8),(8,8),9); desc=hog.compute(cv2.resize(g,(64,128)))
 for n,x in [("input",im),("smoothed",smooth),("sharpened",sharp),("edges",edge),("gradient",mag),("candidate_regions",ann)]: cv2.imwrite(str(out/f"{n}.png"),x)
 (out/"inspection_report.txt").write_text(f"Candidate high-gradient regions: {count}\nHOG descriptor length: {len(desc)}\nCandidates require human verification.")
 print("Candidate regions:",count,"HOG length:",len(desc),"Outputs:",out)
if __name__=="__main__": main()
