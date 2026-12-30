from pathlib import Path
import argparse,cv2,numpy as np
def main():
 p=argparse.ArgumentParser(); p.add_argument("--images",default="calibration_images"); p.add_argument("--cols",type=int,default=9); p.add_argument("--rows",type=int,default=6); p.add_argument("--square",type=float,default=25); a=p.parse_args()
 folder=Path(a.images); out=Path("outputs_task06"); out.mkdir(exist_ok=True)
 files=sum([list(folder.glob(e)) for e in ("*.jpg","*.jpeg","*.png")],[])
 if not files: raise SystemExit("Add multiple chessboard images to "+str(folder))
 obj=np.zeros((a.rows*a.cols,3),np.float32); obj[:,:2]=np.mgrid[0:a.cols,0:a.rows].T.reshape(-1,2)*a.square
 objs=[]; imgs=[]; size=None; saved=[]; crit=(3,30,.001)
 for path in files:
  im=cv2.imread(str(path))
  if im is None: continue
  gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); size=gray.shape[::-1]
  ok,corners=cv2.findChessboardCorners(gray,(a.cols,a.rows),None)
  if ok:
   corners=cv2.cornerSubPix(gray,corners,(11,11),(-1,-1),crit); objs.append(obj); imgs.append(corners); saved.append(im)
 if len(objs)<3: raise SystemExit(f"Only {len(objs)} valid views; at least 3 needed, 10-20 varied views recommended.")
 rms,K,dist,rvec,tvec=cv2.calibrateCamera(objs,imgs,size,None,None)
 for i,im in enumerate(saved[:5]): cv2.imwrite(str(out/f"undistorted_{i}.png"),cv2.undistort(im,K,dist))
 np.savez(out/"parameters.npz",K=K,dist=dist,rvecs=np.array(rvec),tvecs=np.array(tvec),rms=rms)
 (out/"report.txt").write_text(f"Valid views: {len(objs)}\nRMS reprojection error: {rms}\nK:\n{K}\nDistortion:\n{dist}\n")
 print("RMS:",rms,"\nIntrinsic K:\n",K,"\nDistortion:",dist.ravel())
if __name__=="__main__": main()
