import cv2

vidcap = cv2.VideoCapture('Untitled.mp4')
success,image = vidcap.read()
count = 0
frame_skip = 1

while success:
  if count % frame_skip == 0:
    cv2.imwrite("frame%d.jpg" % count, image)
  success,image = vidcap.read()
  print('Read a new frame: ', success)
  count += 1