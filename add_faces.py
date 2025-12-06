import cv2
import pickle
import numpy as np
import os
'''This is my learning and making project'''
#  https://youtu.be/BYCKvM8eZGA?si=XQxBtyg7N6fsv4-U 

# Load the pre-trained Haar Cascade classifier for face detection
# face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

video=cv2.VideoCapture(0)
'''video=cv2.VideoCapture(0) method is used to capture video from the default camera(0).0 indicates the default camera(internal webcame).'''
facedetect=cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')
'''cv2.CascadeClassifier() method is used to load the pre-trained Haar Cascade classifier for face detection.
# 'haarcascade_frontalface_default.xml' is the XML file that contains the trained model for detecting frontal faces.'''
faces_data=[]
i=0
name=input("Enter the name of the person: ")
while True:
    ret,frame=video.read()
    '''video.read() method reads the video frame by frame. and returns two values.
     #which are ret and frame.
    # ret is a boolean variable that returns true if the frame is available.
    # frame is the actual image array representing the current frame.'''
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    '''cv2.cvtColor() method is used to convert the color space of an image.
    Here, it converts the frame from BGR color space to Grayscale color space.'''
    faces=facedetect.detectMultiScale(gray,1.3,5)
    '''detectMultiScale() method is used to detect objects(faces) in the image.
    # The first argument is the input image(gray).
    # The second argument is the scale factor(1.3) which specifies how much the image size is reduced at each image scale.
    # The third argument is the minNeighbors(5) which specifies how many neighbors each candidate rectangle should have to retain it.'''
    for (x,y,w,h) in faces:
        crop_img=frame[y:y+h,x:x+w,:]
        resized_img=cv2.resize(crop_img,(50,50))
        if len(faces_data)<=100 and i%10==0:
            faces_data.append(resized_img)
        i=i+1
        cv2.putText(frame,str(len(faces_data)),(50,50),cv2.FONT_HERSHEY_COMPLEX,1,(50,50,255),2)
        '''cv2.putText() method is used to draw text on an image.
        # The first argument is the image(frame) on which to draw the text.
        # The second argument is the text to be drawn.
        # The third argument is the bottom-left corner of the text (50,50).
        # The fourth argument is the font type(cv2.FONT_HERSHEY_COMPLEX).
        # The fifth argument is the font scale(1).
        # The sixth argument is the color of the text in BGR format(0,255,0) which is green.
        # The seventh argument is the thickness of the text(2).'''
        cv2.rectangle(frame,(x,y),(x+w,y+h),(50,50,255),1)
        '''cv2.rectangle() method is used to draw a rectangle on an image.
        # The first argument is the image(frame) on which to draw the rectangle.
        # The second argument is the top-left corner of the rectangle (x,y).
        # The third argument is the bottom-right corner of the rectangle (x+w,y+h).
        # The fourth argument is the color of the rectangle in BGR format (50,50,255) which is a shade of purple.
        # The fifth argument is the thickness of the rectangle border(2).'''
    cv2.imshow("frame",frame)
    '''cv2.imshow() method is used to display an image in a window.
    # The first argument is the name of the window, and the second argument is the image(frame) to be displayed.'''
    k=cv2.waitKey(1)
    '''cv2.waitKey() method is used to wait for a key event for a specified amount of time.'''
    if k==ord('q') or len(faces_data)==100:
        break
video.release()
cv2.destroyAllWindows() 

faces_data=np.asarray(faces_data)
faces_data=faces_data.reshape(100,-1)

if 'names.pkl' not in os.listdir('data/'):
    names=[name]*100
    with open('data/names.pkl','wb') as f:
        pickle.dump(names,f)
else:
    with open('data/names.pkl','rb' ) as f:
        names=pickle.load(f)
    names=names+ [name]*100
    with open('data/names.pkl','wb') as f:
        pickle.dump(names,f)
if 'faces_data.pkl' not in os.listdir('data/'):
    with open('data/faces_data.pkl','wb') as f:
        pickle.dump(faces_data,f)
else:
    with open('data/faces_data.pkl','rb') as f:
        faces=pickle.load(f)
    faces = np.array(faces)
    faces_data = np.array(faces_data)
    faces = faces.reshape(faces.shape[0], -1)
    faces_data = faces_data.reshape(faces_data.shape[0], -1)
    print("Old dataset shape:", faces.shape)
    print("New batch shape:", faces_data.shape)
    faces=np.concatenate((faces,faces_data),axis=0)
    with open('data/faces_data.pkl','wb') as f:
        pickle.dump(faces,f)
    