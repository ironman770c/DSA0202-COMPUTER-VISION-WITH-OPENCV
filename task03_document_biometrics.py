from pathlib import Path
import sys,cv2,numpy as np
out=Path("outputs_task03"); out.mkdir(exist_ok=True)
def sample():
 im=np.full((600,850,3),245,np.uint8); cv2.rectangle(im,(25,25),(825,575),(0,0,0),3)
 for y,t in [(85,"SAMPLE CITY SERVICE FORM"),(170,"Name: SAMPLE USER"),(235,"Application ID: DEMO-1024"),(300,"Address: SMART CITY ROAD")]:
  cv2.putText(im,t,(70,y),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2)
 cv2.rectangle(im,(650,135),(780,300),(130,150,170),-1); cv2.putText(im,"PHOTO",(675,225),0,.55,(255,255,255),2)
 return im
def main():
 im=cv2.imread(sys.argv[1]) if len(sys.argv)>1 else sample()
 if im is None: raise SystemExit("Cannot read document")
 gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); blur=cv2.GaussianBlur(gray,(5,5),0); edge=cv2.Canny(blur,50,150)
 cs,_=cv2.findContours(edge,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); bound=im.copy()
 if cs: cv2.drawContours(bound,[max(cs,key=cv2.contourArea)],-1,(0,255,0),3)
 coords=np.column_stack(np.where(gray<230))
 corrected=im.copy()
 if len(coords)>20:
  angle=cv2.minAreaRect(coords.astype(np.float32))[-1]; angle=-(90+angle) if angle< -45 else -angle
  h,w=im.shape[:2]; corrected=cv2.warpAffine(im,cv2.getRotationMatrix2D((w//2,h//2),angle,1),(w,h),borderValue=(255,255,255))
 for n,x in [("document_input",im),("edges",edge),("boundary",bound),("corrected",corrected)]: cv2.imwrite(str(out/f"{n}.png"),x)
 try:
  import pytesseract
  txt=pytesseract.image_to_string(corrected); (out/"ocr_text.txt").write_text(txt,encoding="utf8"); print(txt)
 except Exception: print("OCR optional: install Tesseract engine and pytesseract.")
 cascade=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
 faces=cascade.detectMultiScale(gray,1.1,5) if not cascade.empty() else []
 vis=im.copy()
 for x,y,w,h in faces: cv2.rectangle(vis,(x,y),(x+w,y+h),(255,0,0),2)
 cv2.imwrite(str(out/"face_detection_demo.png"),vis)
 print("Face regions:",len(faces),"(use only authorized, consented images). ORB is not secure biometric verification.")
if __name__=="__main__": main()
