
import cv2
import mediapipe as mp
import math


# MEDIAPIPE POSE LANDMARKER

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="pose_landmarker_full.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# SKELETON CONNECTIONS

connections = [
    # Shoulders
    (11, 12),

    # Left arm
    (11, 13),
    (13, 15),

    # Right arm
    (12, 14),
    (14, 16),

    # Torso
    (11, 23),
    (12, 24),
    (23, 24),

    # Left leg
    (23, 25),
    (25, 27),
    (27, 29),
    (29, 31),

    # Right leg
    (24, 26),
    (26, 28),
    (28, 30),
    (30, 32),

    # Left hand
    (15, 17),
    (15, 19),
    (15, 21),

    # Right hand
    (16, 18),
    (16, 20),
    (16, 22)
]


# ANGLE FUNCTION


def calculate_angle(a, b, c):

    angle = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0])
        -
        math.atan2(a[1] - b[1], a[0] - b[0])
    )

    angle = abs(angle)

    if angle > 180:
        angle = 360 - angle

    return angle


# GET LANDMARK POSITION

def point(landmarks, index):

    return (
        landmarks[index].x,
        landmarks[index].y
    )


# YOGA POSE DETECTION


def detect_yoga_pose(landmarks):

    
    # IMPORTANT LANDMARKS
    

    left_shoulder = point(landmarks, 11)
    right_shoulder = point(landmarks, 12)

    left_elbow = point(landmarks, 13)
    right_elbow = point(landmarks, 14)

    left_wrist = point(landmarks, 15)
    right_wrist = point(landmarks, 16)

    left_hip = point(landmarks, 23)
    right_hip = point(landmarks, 24)

    left_knee = point(landmarks, 25)
    right_knee = point(landmarks, 26)

    left_ankle = point(landmarks, 27)
    right_ankle = point(landmarks, 28)

    left_foot = point(landmarks, 31)
    right_foot = point(landmarks, 32)


    
    # CALCULATE ANGLES
    
    left_elbow_angle = calculate_angle(
        left_shoulder,
        left_elbow,
        left_wrist
    )

    right_elbow_angle = calculate_angle(
        right_shoulder,
        right_elbow,
        right_wrist
    )

    left_knee_angle = calculate_angle(
        left_hip,
        left_knee,
        left_ankle
    )

    right_knee_angle = calculate_angle(
        right_hip,
        right_knee,
        right_ankle
    )


    # ARM POSITIONS

    arms_horizontal = (
        abs(left_wrist[1] - left_shoulder[1]) < 0.15
        and
        abs(right_wrist[1] - right_shoulder[1]) < 0.15
    )


    arms_up = (
        left_wrist[1] < left_shoulder[1]
        and
        right_wrist[1] < right_shoulder[1]
    )


    
    # TREE POSE
    
    # One knee bent while the other leg remains straight.
    tree_left = (
        left_knee_angle < 100
        and
        right_knee_angle > 155
    )

    tree_right = (
        right_knee_angle < 100
        and
        left_knee_angle > 155
    )

    if tree_left or tree_right:

        if tree_left:
            correction = "Good! Keep your right leg straight."

        else:
            correction = "Good! Keep your left leg straight."

        return "Tree Pose", correction, left_knee_angle, right_knee_angle


    
    # WARRIOR II
    

    warrior = (
        70 < left_knee_angle < 130
        and
        150 < right_knee_angle < 180
        and
        arms_horizontal
    )

    warrior_reverse = (
        70 < right_knee_angle < 130
        and
        150 < left_knee_angle < 180
        and
        arms_horizontal
    )


    if warrior or warrior_reverse:

        if warrior:
            if left_knee_angle < 70:
                correction = "Straighten your left knee slightly."

            elif left_knee_angle > 130:
                correction = "Bend your left knee more."

            else:
                correction = "Good Warrior II position!"

        else:
            if right_knee_angle < 70:
                correction = "Straighten your right knee slightly."

            elif right_knee_angle > 130:
                correction = "Bend your right knee more."

            else:
                correction = "Good Warrior II position!"

        return "Warrior II", correction, left_knee_angle, right_knee_angle


    
    # SQUAT
    
    squat = (
        left_knee_angle < 130
        and
        right_knee_angle < 130
    )


    if squat:

        if left_knee_angle < 70 or right_knee_angle < 70:

            correction = "Raise your hips slightly."

        elif left_knee_angle > 130 or right_knee_angle > 130:

            correction = "Bend your knees more."

        else:

            correction = "Good squat position!"

        return "Squat", correction, left_knee_angle, right_knee_angle


    
    # MOUNTAIN / STANDING POSE
    

    standing = (
        left_knee_angle > 160
        and
        right_knee_angle > 160
    )


    if standing:

        # Arms above shoulder
        if arms_up:

            return (
                "Mountain Pose",
                "Good! Keep your body straight.",
                left_knee_angle,
                right_knee_angle
            )

        else:

            return (
                "Standing Pose",
                "Stand tall and keep your shoulders relaxed.",
                left_knee_angle,
                right_knee_angle
            )


    
    # UNKNOWN
    

    return (
        "Unknown Pose",
        "Adjust your body position.",
        left_knee_angle,
        right_knee_angle
    )



# OPEN WEBCAM

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("Could not open webcam")
    exit()


frame_number = 0


# START LANDMARKER

with PoseLandmarker.create_from_options(options) as landmarker:

    while True:

        ret, frame = camera.read()

        if not ret:

            print("Could not read webcam")
            break


        
        # MIRROR IMAGE
        
        frame = cv2.flip(frame, 1)


        height, width, _ = frame.shape


        
        # CONVERT IMAGE
        

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )


        # TIMESTAMP
        

        timestamp = frame_number * 33
        frame_number += 1


        
        # DETECT BODY
        

        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )


        
        # IF PERSON DETECTED
        
        if result.pose_landmarks:

            for landmarks in result.pose_landmarks:


                
                # DRAW 33 LANDMARKS
                

                for landmark in landmarks:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    if (
                        0 <= x < width
                        and
                        0 <= y < height
                    ):

                        cv2.circle(
                            frame,
                            (x, y),
                            5,
                            (0, 255, 0),
                            -1
                        )


                
                # DRAW SKELETON
                

                for start, end in connections:

                    x1 = int(
                        landmarks[start].x * width
                    )

                    y1 = int(
                        landmarks[start].y * height
                    )

                    x2 = int(
                        landmarks[end].x * width
                    )

                    y2 = int(
                        landmarks[end].y * height
                    )


                    cv2.line(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )


                # YOGA POSE
                

                pose, feedback, left_knee, right_knee = detect_yoga_pose(
                    landmarks
                )


                # DISPLAY POSE
                

                cv2.putText(
                    frame,
                    "Pose: " + pose,
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )


                
                # DISPLAY FEEDBACK
                

                cv2.putText(
                    frame,
                    "Feedback: " + feedback,
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )


                # DISPLAY TRACKING
                
                cv2.putText(
                    frame,
                    "Body Tracking: ACTIVE",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )


                
                # DISPLAY ANGLES
               
                cv2.putText(
                    frame,
                    f"Left Knee: {int(left_knee)}",
                    (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2
                )


                cv2.putText(
                    frame,
                    f"Right Knee: {int(right_knee)}",
                    (20, 170),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2
                )


        # SHOW WEBCAM
        
        cv2.imshow(
            "AI Yoga Pose Detection",
            frame
        )


        # QUIT
        
        if cv2.waitKey(1) & 0xFF == ord("q"):

            break


# CLOSE


camera.release()
cv2.destroyAllWindows()
