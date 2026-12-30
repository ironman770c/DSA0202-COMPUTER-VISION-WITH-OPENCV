from pathlib import Path
import cv2,numpy as np
out=Path("outputs_task07"); out.mkdir(exist_ok=True)
def main():
 rng=np.random.default_rng(7); left=rng.integers(0,256,(240,480),dtype=np.uint8); left=cv2.GaussianBlur(left,(3,3),0)
 shift=12; right=np.zeros_like(left); right[:,:-shift]=left[:,shift:]
 stereo=cv2.StereoBM_create(numDisparities=64,blockSize=15); disp=stereo.compute(left,right).astype(np.float32)/16
 vis=cv2.normalize(disp,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
 for n,x in [("left",left),("right",right),("disparity",vis)]: cv2.imwrite(str(out/f"{n}.png"),x)
 print("Synthetic disparity shift:",shift,"px. Example Z=fB/d=500*0.12/12 = 5.0 m.")
 print("StereoBM positive disparity pixels:",int((disp>0).sum()))
 print("Real metric depth requires calibrated, rectified stereo images.")
if __name__=="__main__": main()
