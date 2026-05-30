from ultralytics import YOLO
import cv2
import torch
from PIL import Image
from datetime import datetime
import tensorflow as tf
import numpy as np
import os
from datetime import datetime, timedelta, timezone
from app.services import storage

identify_players_model = YOLO("app/services/Travel-Detection-Resources/Hydra-Model/best_repacked.pt")
identify_players_model.info()
posemodel = YOLO("app/services/Travel-Detection-Resources/Pose-Model/yolo26n-pose.pt")
action_model = tf.keras.models.load_model('app/services/Travel-Detection-Resources/best_neural_net_no_walk.keras')
action_model_mean = np.load('app/services/Travel-Detection-Resources/mean-no-walk.npy')
action_model_std = np.load('app/services/Travel-Detection-Resources/std-no-walk.npy')
action_classes = {0 : "dribble", 1: "ball in hand"}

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



def travel_detection(video_path, output_path, job_id, filename, job_info_dict, logger, started_at, live=False, showAnnotations=True):
    videoCap = cv2.VideoCapture(video_path)
    if not videoCap.isOpened():
        raise RuntimeError("Could not open the uploaded video file.")
    fps = videoCap.get(cv2.CAP_PROP_FPS)
    width = int(videoCap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(videoCap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(videoCap.get(cv2.CAP_PROP_FRAME_COUNT))
    cancelled = False

    total_detections = 0
    inference_runs = 0

    job_info_dict["total"] = total_frames
    job_info_dict["video_fps"] = round(fps, 2)
    job_info_dict["resolution"] = f"{width}x{height}"

    job_info_dict["total"] = total_frames
    logger.info(
        "Job %s — processing '%s': %dx%d @ %.2f fps, ~%d frames",
        job_id, filename, width, height, fps, total_frames,
    )
    output_video_writer = cv2.VideoWriter(f"{output_path}", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not output_video_writer.isOpened():
        output_video_writer.release()
        raise RuntimeError("Failed to initialise video writer.")
    

    nextFrame, frame = videoCap.read()
    player_in_possession_id_last_frame = None
    player_in_possession_actions = []
    player_in_possesion_keypoints = []
    player_in_possession_id = None
    player_in_possession_position = None
    player_in_possession_distance_to_ball = None
    frames_since_last_sample = 0
    travel_persistence = 0
    frame_index = 0
    cleanup_out_path = False
    try:
        while nextFrame:
            if job_info_dict.get("cancelled"):
                cancelled = True
                break
            inference_runs += 1
            player_ball_model_results = identify_players_model.track(frame, save=False, persist=True, conf=0.7)
            if player_ball_model_results:
                prediction = player_ball_model_results[0]
                class_dict = prediction.names
                main_ball_position = None
                main_ball_confidence = None
                travel_label = False
                for box in prediction.boxes:
                    total_detections += 1
                    class_id = int(box.cls)
                    if class_dict[class_id] == "ball":
                        ball_position = box.xywh[0, :2]
                        ball_confidence = float(box.conf)
                        ## Check if multiple balls have been detected, and take the one with the highest confidence
                        if main_ball_position is None or ball_confidence > main_ball_confidence:
                            main_ball_position = ball_position
                            main_ball_confidence = ball_confidence
                    else:
                        continue ## We need the ball position before we can do any player detection (for determining possession)
                if main_ball_position is not None:
                    player_in_possession_id = None
                    player_in_possession_position = None
                    player_in_possession_distance_to_ball = None # Only reset player in possession if a ball is detected, else keep the same player in posession as the last frame
                    for box in prediction.boxes:
                        class_id = int(box.cls)
                        if class_dict[class_id] == "human":
                            x1, y1, x2, y2 = map(int, box.xyxy[0]) # Bounding box coordinates
                            if player_in_possession_id is None:
                                if ball_in_bounds((x1, y1, x2, y2), main_ball_position): ## Only deem the player in possession if the ball is close enough to them
                                    player_in_possession_id = int(box.id)
                                    player_in_possession_position = box.xywh[0, :2]
                                    player_in_possession_distance_to_ball = torch.dist(player_in_possession_position, main_ball_position)  
                            else:
                                ## if there is already a player in possession, find the player closest to the ball
                                player_position = box.xywh[0,:2]
                                distance_to_ball = torch.dist(player_position, main_ball_position)
                                if distance_to_ball < player_in_possession_distance_to_ball and ball_in_bounds((x1, y1, x2, y2), main_ball_position):
                                    player_in_possession_id = int(box.id)
                                    player_in_possession_position = player_position
                                    player_in_possession_distance_to_ball = distance_to_ball
                if showAnnotations:
                    ## Draw the player bounding boxes
                    img = player_ball_model_results[0].plot(font_size=20, pil=False)
                if player_in_possession_id is not None:
                    ## If there's a player in possession, get their pose keypoints and check for a travel
                    for box in prediction.boxes:
                        if int(box.id) == player_in_possession_id:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            if showAnnotations:
                                ## Draw the in posession bounding box and label
                                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2) 
                                cv2.rectangle(img, (x1, y1-20), (x1+130, y1), (0, 0, 255), -1)
                                cv2.putText(img, "in possession", (x1+2, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                            pose_results = posemodel(img)
                            if pose_results:
                                for person in pose_results[0].keypoints.data:
                                    keypoints_in_bounds = True
                                    for index, keypoint in enumerate(person):
                                        keypoint_x, keypoint_y, confidence = keypoint
                                        ## Filter for the player who's pose keypoints are all in the in posession bounding box
                                        if not(x1 <= keypoint_x <= x2 and y1 <= keypoint_y <= y2):
                                            keypoints_in_bounds = False
                                            break
                                    if keypoints_in_bounds:
                                        for _, keypoint in enumerate(person):
                                            keypoint_x, keypoint_y, _ = keypoint
                                            if showAnnotations:
                                                cv2.circle(img, (int(keypoint_x.item()), int(keypoint_y.item())), 5, (0, 255, 0), -1)
                                            normalised_x = keypoint_x.item() / width
                                            normalised_y = keypoint_y.item() / height
                                            if player_in_possession_id_last_frame == player_in_possession_id:
                                                frames_since_last_sample+=1
                                                ##if frames_since_last_sample >= sammple_rate:
                                                frames_since_last_sample = 0
                                                ## Accumulate the player's keypoints over multiple frames
                                                player_in_possesion_keypoints.append(normalised_x)
                                                player_in_possesion_keypoints.append(normalised_y)
                                            else:
                                                ## If a new player is in possession, reset the accumulated keypoints and actions
                                                player_in_possesion_keypoints = []
                                                player_in_possession_actions = []
                                                frames_since_last_sample = 0
                                                player_in_possession_id_last_frame = player_in_possession_id 
                                                player_in_possesion_keypoints.append(normalised_x)
                                                player_in_possesion_keypoints.append(normalised_y)
                                        break
                    if len(player_in_possesion_keypoints) > 544:
                        print("MORE THAN 17 KEYPOINTS DETECTED")
                    if len(player_in_possesion_keypoints) == 544:
                        ## If we have 16 frames of keypoints for the player, we predict their action with the neural network
                        keypoints = np.array(player_in_possesion_keypoints).reshape(1, 16, 34)
                        keypoints = (keypoints - action_model_mean) / (action_model_std + 1e-8)
                        action_prediction = action_model.predict(keypoints)
                        action_class = action_classes[np.argmax(action_prediction)]
                        player_in_possession_actions.append(action_class)
                        if showAnnotations:
                            ## Show the player's action on the video
                            cv2.putText(img, action_class, (width // 2, height -10), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
                        if player_in_possession_actions[::-1][:3] == ["dribble", "ball in hand", "dribble"]:
                            ## If the player was dribbling, then had the ball in their hand, then dribbled again, display a label indicating that they have travelled
                            cv2.putText(img, "DOUBLE DRIBBLE!", (width // 2, height -30), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (245, 0, 20), 2)
                            travel_persistence = 30 ## How many frames to show the travel label for
                            travel_label = True
                        player_in_possesion_keypoints = []
                    elif player_in_possession_id == player_in_possession_id_last_frame and player_in_possession_actions:
                        cv2.putText(img, player_in_possession_actions[-1], (width // 2, height -10), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2) 
                if travel_persistence > 0 and not travel_label:
                    ## Display the travel label for a few frames after the frame where it is detected
                    cv2.putText(img, "DOUBLE DRIBBLE!", (width // 2, height -30), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (245, 0, 20), 2)
                output_video_writer.write(img)
            frame_index += 1
            job_info_dict["frame"] = frame_index
            if frame_index % 100 == 0:
                logger.info("Job %s — %d/%d frames", job_id, frame_index, total_frames)
            travel_persistence-=1
            nextFrame, frame = videoCap.read()
    except Exception as exc:
        logger.warning(
            "Job %s — inference failed on frame %d, skipping. Reason: %s",
            job_id, frame_index, exc,
        )
        logger.warning(exc)
        raise RuntimeError(f"Inference failed on frame {frame_index}")
    finally:    
        videoCap.release()
        output_video_writer.release()
    completed_at = datetime.now(timezone.utc)
    duration = (completed_at - started_at).total_seconds()
    if cancelled:
        logger.info("Job %s — cancelled after %d frames (%.1fs)", job_id, frame_index, duration)
        job_info_dict["status"] = "cancelled"
        return
    
    throughput = frame_index / duration if duration > 0 else 0
    logger.info(
        "Job %s — finished %d frames for '%s' in %.1fs (%.1f fps throughput)",
        job_id, frame_index, filename, duration, throughput,
    )

    expires_at = (
        datetime.now(timezone.utc) + timedelta(days=storage.VIDEO_TTL_DAYS)
    ).isoformat()

    # Try R2 first; fall back to local disk if R2 is not configured or upload fails
    r2_url = storage.upload(output_path, f"{job_id}.mp4")
    if r2_url:
        logger.info("Job %s — uploaded to R2: %s", job_id, r2_url)
        job_info_dict["output_url"] = r2_url
        job_info_dict["output_path"] = None
        job_info_dict["storage"] = "r2"
        cleanup_out_path  # local copy no longer needed
    else:
        logger.info("Job %s — R2 not available, keeping on local disk", job_id)
        job_info_dict["output_url"] = None
        job_info_dict["output_path"] = output_path
        job_info_dict["storage"] = "local"

    job_info_dict["expires_at"] = expires_at
    job_info_dict["filename"] = filename
    job_info_dict["processing_duration_seconds"] = round(duration, 2)
    job_info_dict["throughput_fps"] = round(throughput, 1)
    job_info_dict["avg_detections"] = round(total_detections / inference_runs, 1) if inference_runs > 0 else 0
    job_info_dict["status"] = "done"