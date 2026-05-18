from ultralytics import YOLO
import cv2
import torch
from PIL import Image
from datetime import datetime
import tensorflow as tf
import numpy as np

identify_players_model = YOLO("comp6030-group-project/Hydra-Model/best_repacked.pt")
identify_players_model.info()
posemodel = YOLO("yolo26n-pose.pt")
action_model = tf.keras.models.load_model('comp6030-group-project/backend/best_neural_net_no_walk.keras')
action_model_mean = np.load('comp6030-group-project/backend/mean-no-walk.npy')
action_model_std = np.load('comp6030-group-project/backend/std-no-walk.npy')
action_classes = {0 : "dribble", 1: "ball in hand"}
two_class_classes = {0 : "moving", 1 : "ball in hand"}
sammple_rate = 3


def ball_in_bounds(box_coordinates, ball_position):
    """
    Function to check if the ball is close enough to the player to be considered in their possession.
    """
    x1, y1, x2, y2 = box_coordinates
    print(ball_position[0].item())
    ball_x = ball_position[0].item()
    ball_y = ball_position[1].item()
    print(ball_position[1].item())
    if x1 <= ball_x <= x2 and y1 <= ball_y <= y2:
        return True
    else:
        # return False
        y_threshold = (y2 - y1) / 5
        x_threshold = x2 - x1
        print(x_threshold)
        print(y_threshold)
        print(x1 - x_threshold <= ball_x <= x2 + x_threshold)
        if x1 - x_threshold <= ball_x <= x2 + x_threshold and ball_y >= y1 - y_threshold:
            return True
    return False



def video_to_analyse(live=False, showAnnotations=True, video_path='comp6030-group-project/backend/bball-pics/testvid-1.mp4'):
    #testOutput = model("./bball-pics/testvid1.mp4", save=True, line_width=1)
    videoCap = cv2.VideoCapture(video_path)
    fps = videoCap.get(cv2.CAP_PROP_FPS)
    width = int(videoCap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(videoCap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_video = cv2.VideoWriter(f"/Users/tobzz/Documents/3rd-Year/Group-Project/Annotated-Vids/annotated_output_{datetime.now().strftime("%d-%m-%Y-%H-%M-%S")}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    nextFrame, frame = videoCap.read()
    player_in_possession_id_last_frame = None
    player_in_possession_actions = []
    player_in_possesion_keypoints = []
    player_in_possession_id = None
    player_in_possession_position = None
    player_in_possession_distance_to_ball = None
    framecount = 0
    frames_since_last_sample = 0
    travel_persistence = 0
    while nextFrame:
        ## We can add a check for if live here to stream the video from the webcam
        results = identify_players_model.track(frame, save=False, persist=True, conf=0.7)
        ##results[0].show()
        
        if results:
            prediction = results[0]
            class_dict = prediction.names
            main_ball_position = None
            main_ball_confidence = None
            travel_label = False
            player_active_dribble_dict = {} ## Dictionary storing whether the player has an active dribble or not, key - player id, value - boolean
            
            for box in prediction.boxes:
                class_id = int(box.cls)
                if class_dict[class_id] == "ball":
                    ball_position = box.xywh[0, :2]
                    ball_confidence = float(box.conf)
                    ## Check if multiple balls have been detected, and take the one with the highest confidence
                    if main_ball_position is None or ball_confidence > main_ball_confidence:
                        main_ball_position = ball_position
                        main_ball_confidence = ball_confidence
                else:
                    continue ## No action for the rim
            if main_ball_position is not None:
                player_in_possession_id = None
                player_in_possession_position = None
                player_in_possession_distance_to_ball = None # Only reset player in possession if a ball is detected, else keep the same player in posession as the last frame
                for box in prediction.boxes:
                    class_id = int(box.cls)
                    if class_dict[class_id] == "human":
                        x1, y1, x2, y2 = map(int, box.xyxy[0]) # Bounding box coordinates
                        if player_in_possession_id is None:
                            if ball_in_bounds((x1, y1, x2, y2), main_ball_position):
                                player_in_possession_id = int(box.id)
                                player_in_possession_position = box.xywh[0, :2]
                                player_in_possession_distance_to_ball = torch.dist(player_in_possession_position, main_ball_position)  
                        else:
                            print(box.xywh[0])
                            player_position = box.xywh[0,:2]
                            distance_to_ball = torch.dist(player_position, main_ball_position)
                            if distance_to_ball < player_in_possession_distance_to_ball and ball_in_bounds((x1, y1, x2, y2), main_ball_position):
                                player_in_possession_id = int(box.id)
                                player_in_possession_position = player_position
                                player_in_possession_distance_to_ball = distance_to_ball
            img = results[0].plot(font_size=20, pil=False)
            SKELETON = [
                (0, 1), (0, 2), (1, 3), (2, 4),
                (5, 6),
                (5, 7), (7, 9), (6, 8), (8, 10),
                (5, 11), (6, 12), (11, 12),
                (11, 13), (13, 15), (12, 14), (14, 16)
            ]
            if player_in_possession_id is not None:
                ##Do pose estimation on the image
                ## Only do pose estimation on the player in posession, maybe filter the pose keypoints for the ones in the box
                for box in prediction.boxes:
                    if int(box.id) == player_in_possession_id:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        if showAnnotations:
                            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2) 
                            cv2.rectangle(img, (x1, y1-20), (x1+130, y1), (0, 0, 255), -1)
                            cv2.putText(img, "in possession", (x1+2, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        pose_results = posemodel(img)
                        if pose_results:
                            print(len(pose_results))
                            print(len(pose_results[0].keypoints))
                            ##img = pose_results[0].plot(font_size=20, pil=False)
                            player_in_possession_pose_id = None
                            for person in pose_results[0].keypoints.data:
                                keypoints_in_bounds = True
                                for index, keypoint in enumerate(person):
                                    keypoint_x, keypoint_y, confidence = keypoint
                                    if not(x1 <= keypoint_x <= x2 and y1 <= keypoint_y <= y2):
                                        keypoints_in_bounds = False
                                        break
                                if keypoints_in_bounds:
                                    for index, keypoint in enumerate(person):
                                        keypoint_x, keypoint_y, _ = keypoint
                                        if showAnnotations:
                                            cv2.circle(img, (int(keypoint_x.item()), int(keypoint_y.item())), 5, (0, 255, 0), -1)
                                        # Only draw if the person's keypoints are within the possession player's box

                                        normalised_x = keypoint_x.item() / width
                                        normalised_y = keypoint_y.item() / height
                                        if player_in_possession_id_last_frame == player_in_possession_id:
                                            frames_since_last_sample+=1
                                            ##if frames_since_last_sample >= sammple_rate:
                                            frames_since_last_sample = 0
                                            player_in_possesion_keypoints.append(normalised_x)
                                            player_in_possesion_keypoints.append(normalised_y)
                                        else:
                                            player_in_possesion_keypoints = []
                                            player_in_possession_actions = []
                                            frames_since_last_sample = 0
                                            player_in_possession_id_last_frame = player_in_possession_id 
                                            player_in_possesion_keypoints.append(normalised_x)
                                            player_in_possesion_keypoints.append(normalised_y)
                                    break
                if len(player_in_possesion_keypoints) > 544:
                    print("MORE THAN 17 KEYPOINTS DETECTED, CHECK THIS")
                if len(player_in_possesion_keypoints) == 544:
                    keypoints = np.array(player_in_possesion_keypoints).reshape(1, 16, 34)
                    keypoints = (keypoints - action_model_mean) / (action_model_std + 1e-8)
                    action_prediction = action_model.predict(keypoints)
                    action_class = action_classes[np.argmax(action_prediction)]
                    player_in_possession_actions.append(action_class)
                    if showAnnotations:
                        cv2.putText(img, action_class, (width // 2, height -10), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
                    if player_in_possession_actions[::-1][:3] == ["dribble", "ball in hand", "dribble"]:
                        cv2.putText(img, "DOUBLE DRIBBLE", (width // 2, height -30), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
                        travel_persistence = 30
                        travel_label = True
                    player_in_possesion_keypoints = []
                elif player_in_possession_id == player_in_possession_id_last_frame and player_in_possession_actions:
                    cv2.putText(img, player_in_possession_actions[-1], (width // 2, height -10), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2) 
                ##player_in_possession_id_last_frame = player_in_possession_id    
            else:
                ##player_in_possession_id_last_frame = None
                pass
            if travel_persistence > 0 and not travel_label:
                cv2.putText(img, "DOUBLE DRIBBLE", (width // 2, height -30), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (245, 0, 20), 2)
            output_video.write(img)
        framecount += 1
        travel_persistence-=1
        nextFrame, frame = videoCap.read()
    videoCap.release()
    output_video.release()


video_to_analyse(False, True, "comp6030-group-project/backend/bball-pics/Travel-Vid-2.mp4")