import cv2, glob

for fn in glob.glob('./*/*.png'):
    img = cv2.imread(fn)
    img = img[:,::-1]
    cv2.imwrite(fn+'.png', img)