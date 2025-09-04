import cv2
import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import timeit

def numpy_pairwise_combinations(x):
    idx = np.stack(np.triu_indices(len(x), k=1), axis=-1)
    return x[idx]

class PointFinder:
    def __init__(self, example_frame) -> None:
        self.example_img = example_frame
        self.example_gray = cv2.cvtColor(self.example_img, cv2.COLOR_BGR2GRAY)

        self.lower_yellow = np.array([20,100,100], dtype=np.uint8)
        self.upper_yellow = np.array([30,255,255], dtype=np.uint8)

        self.lower_white = np.array([0,0,200], dtype=np.uint8)
        self.upper_white = np.array([255,50,255], dtype=np.uint8)

        self.mask_area = np.zeros_like(self.example_gray)
        width = self.example_img.shape[1]
        height = self.example_img.shape[0]
        cv2.rectangle(self.mask_area, (0, height//2), (width, height), 1, -1)


    def find_lines(self, src):
        hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
        # gray = cv2.cvtColor(src,cv2.COLOR_BGR2GRAY)

        blur = cv2.GaussianBlur(src, (3,3),0) 
        edges = cv2.Canny(blur, 50, 150)

        mask_yellow = cv2.inRange(hsv, self.lower_yellow, self.upper_yellow)
        mask_white = cv2.inRange(hsv, self.lower_white, self.upper_white)

        masked_img = cv2.bitwise_and(edges, cv2.bitwise_or(mask_white, mask_yellow))

        masked_img = cv2.bitwise_and(masked_img, self.mask_area)

        lines = cv2.HoughLinesP(masked_img, 1, np.pi / 180, 50, 100, 50, 10)

        return lines

    def find_vanishing_point(self, src):
        lines = self.find_lines(src)
        if lines is None:
            return None
        
        p1s = np.hstack([lines[:, 0, :2], np.ones((len(lines), 1))])
        p2s = np.hstack([lines[:, 0, 2:], np.ones((len(lines), 1))])
        h_lines = np.cross(p1s, p2s)

        line_pairs = numpy_pairwise_combinations(h_lines)

        i_points = np.cross(line_pairs[:, 0], line_pairs[:, 1])

        i_points = i_points[np.abs(i_points[:, 2])  > 1e-8]

        real_points = np.stack([i_points[:,0]/i_points[:,2], i_points[:,1]/i_points[:,2]], axis=1)

        in_img = real_points[(real_points[:,0] > 0) & (real_points[:,0] < src.shape[1]) & (real_points[:,1] > 0) & (real_points[:,1] < src.shape[0])].round().astype(np.int32)

        med = np.median(in_img, 0)
        std = np.std(in_img, 0)

        filtered = in_img[np.all(np.abs(in_img - med) < std/8, axis=-1), :]

        if len(filtered) < 1:
            return None

        vanishing_point = np.mean(filtered, 0)
        vanishing_point = np.hstack((vanishing_point, [1]))
        return vanishing_point

class Camera:
    def __init__(self, file_name, fov_x_deg, fov_y_deg ):
        frame = self.first_frame
        self.img_width = frame.shape[1]
        self.img_height = frame.shape[0]
        self.size = (self.img_width, self.img_height)

        self.cx, self.cy = (self.img_width//2, self.img_height//2)

        self.point_finder = PointFinder(frame)

        fov_x = np.deg2rad(fov_x_deg)
        fov_y = np.deg2rad(fov_y_deg)
        self.fx = self.cx / np.tan(fov_x/2)
        self.fy = self.cy / np.tan(fov_y/2)


        self.camera_matrix = np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0,  0,  1]
        ])

        self.square = np.array([
            [-0.3, 0, -1],
            [-0.3, 0,  1],
            [ 0.3, 0,  1],
            [ 0.3, 0, -1]
        ])*4

        self.square_h = np.hstack((self.square, np.ones((len(self.square), 1))))

        self.arrow_boundries = np.array([
            [0, 1000],
            [0, 0],
            [500, 0],
            [500, 1000]
        ], np.float32)

        arrow = np.array([
            [250, 0],
            [450, 300],
            [350, 300],
            [350, 900],
            [150, 900],
            [150, 300],
            [50, 300],
        ])

        self.arrow_img = np.zeros((1000, 500, 3))

        cv2.fillPoly(self.arrow_img, [arrow], (0, 255, 255))


    def init_kalman(self, q, r):
        vp = self.point_finder.find_vanishing_point(self.first_frame)

        self.xhatminus =  None
        self.Pminus = None
        self.xhat = None
        self.xhat_p = vp[:2]
        self.P = None
        self.P_p = np.identity(2)

        self.H = np.array([[1,0], [0,1]])
        self.Q = q * np.identity(2)
        self.R = r

        self.A = np.array([[1,0], [0,1]])

    def update_kalman(self, measured):
        self.xhatminus = self.A@self.xhat_p
        self.Pminus = self.A@self.P_p@self.A.T+self.Q

        # measurement update
        self.K = (self.Pminus@self.H.T/( self.H@self.Pminus.T@self.H.T+self.R ))
        self.xhat = self.xhatminus+self.K@(measured[:2]-self.H@self.xhatminus)
        self.P = (1-self.K)*self.Pminus

        self.xhat_p = self.xhat
        self.P_p = self.P

        calculated = np.hstack((self.xhat, [1]))
        return calculated
    
    def calc_perspective(arbitrary_point, vanishing_point):
        vanishing_point = np.float32(vanishing_point)
        arbitrary_point = np.float32(arbitrary_point)
        center_line = np.cross(vanishing_point, arbitrary_point)

        dx = np.array([100, 0, 0])
        dy = 100
        lower_line = np.array([0, 1, -arbitrary_point[1]-dy])
        upper_line = np.array([0, 1, -arbitrary_point[1]+dy])

        l_c = np.cross(lower_line, center_line)
        l_c /= l_c[2]
        ll = l_c - dx
        lr = l_c + dx

        left_line = np.cross(ll, vanishing_point)
        right_line = np.cross(lr, vanishing_point)

        ul = np.cross(left_line, upper_line)
        ul /= ul[2]

        ur = np.cross(right_line, upper_line)
        ur /= ur[2]

        perspective_points = np.vstack([ll, ul, ur, lr])[:, :2]
        return perspective_points

    def project_square(self, vanishing_point, center3d):
        vp = vanishing_point

        angle_x = np.arctan((vp[0]-self.cx)/self.fx)
        angle_y = np.arctan(-(vp[1]-self.cy)/self.fy)
        rotation_x = np.array([
            [np.cos(angle_x), 0, np.sin(angle_x)],
            [0,1,0],
            [-np.sin(angle_x), 0, np.cos(angle_x)],
        ])
        rotation_y = np.array([
            [1, 0, 0],
            [0, np.cos(angle_y), -np.sin(angle_y)],
            [0, np.sin(angle_y), np.cos(angle_y)],
        ])

        rotation = rotation_x@rotation_y

        E = np.hstack([rotation, center3d.T])

        points = (self.camera_matrix@E@self.square_h.T).T.astype(np.float32)

        points_fixed = (points[:, :2].T / points[:, 2]).T

        return points_fixed

    
class Image(Camera):
    def __init__(self, file_name, fov_x_deg, fov_y_deg):
        self.first_frame = cv2.imread(file_name)
        super().__init__(file_name, fov_x_deg, fov_y_deg)

    def process(self):
        frame = self.first_frame
        center3d = np.array([[0, 2.5, 10]])
        calculated = self.point_finder.find_vanishing_point(frame)
        if calculated is None:
            print("Vanishing Point not found")
            return

        projected_points = self.project_square(calculated, center3d)
        PT = cv2.getPerspectiveTransform(self.arrow_boundries, projected_points)
        
        # edited_frame = frame.copy()
        warped_arrow = cv2.warpPerspective(self.arrow_img, PT, (frame.shape[1],frame.shape[0]))
        mask = warped_arrow.any(axis=2)

        frame[mask] = warped_arrow[mask]
        cv2.imwrite('out.png', frame)

class Video(Camera):
    def __init__(self, file_name, fov_x_deg, fov_y_deg):
        self.cap = cv2.VideoCapture(file_name)
        ret, frame = self.cap.read()
        if not ret:
            print("Cannot Read file")
            raise IOError
        self.first_frame = frame
        super().__init__(file_name, fov_x_deg, fov_y_deg)
        
    def play(self):
        i = 0
        last_point = None

        self.init_kalman(3, 5000)

        result = cv2.VideoWriter('out.avi',  
                         cv2.VideoWriter_fourcc(*'MJPG'), 
                         24, self.size) 
        try:
            while(self.cap.isOpened()):
                i += 1
                frame = None
                if i == 1:
                    frame = self.first_frame
                else:
                    ret, frame = self.cap.read()
                    if not ret:
                        break

                
                
                vanishing_point = self.point_finder.find_vanishing_point(frame)

                if vanishing_point is not None:
                    calculated = self.update_kalman(vanishing_point)
                    last_point = calculated
                else:
                    calculated = last_point
                

                # arbitrary_point = np.array([1000, 800, 1])
                # perspective_points = self.calc_perspective(arbitrary_point, calculated)
                # PT = cv2.getPerspectiveTransform(self.arrow_boundries, perspective_points.astype(np.float32))
                
                center3d = np.array([[0, 2.5, 10]])
                projected_points = self.project_square(calculated, center3d)
                PT = cv2.getPerspectiveTransform(self.arrow_boundries, projected_points)
                
                # edited_frame = frame.copy()
                warped_arrow = cv2.warpPerspective(self.arrow_img, PT, (frame.shape[1],frame.shape[0]))
                mask = warped_arrow.any(axis=2)

                frame[mask] = warped_arrow[mask]
                
                cv2.imshow("Frame", frame)
                result.write(frame)

                key = cv2.waitKey(1) & 0xFF

                # if the `q` key was pressed, break from the loop
                if key == ord("q"):
                    break
        finally:
            self.cap.release()
            result.release()
            cv2.destroyAllWindows()

if __name__ == '__main__':

    file_name = 'highway1.mp4'
    camera = Video(file_name, 66.4, 52.5)
    camera.play()

    # file_name = "./frames/street3_f745.png"
    # camera = Image(file_name, 66.4, 52.5)
    # camera.process()






