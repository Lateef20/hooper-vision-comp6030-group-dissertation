import tensorflow as tf
import numpy as np
import json
import random

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

keypoints = []
labels = []

classes = ["block", "pass", "run", "dribble", "shoot", 
           "ball in hand", "defense", "pick", "no_action", "walk", "discard"]

class_dict = {0 : "block", 1 : "pass", 2 : "run", 3: "dribble", 4: "shoot", 5 : "ball in hand", 6 : "defense", 7: "pick" , 8 : "no_action" , 9 : "walk" , 10: "discard"}

simple_classes = ["dribble", "ball in hand", "walk"]

with open("comp6030-group-project/backend/keypoints_and_labels.json", "r") as f:
    data = json.load(f)
    keypoints = data["keypoints"]
    labels = data["labels"]

walk_keypoints = []
walk_labels = []
ball_keypoints = []
ball_labels = []
dribble_keypoints = []
dribble_labels = []
walk_count = 0
ball_in_hand_count = 0
dribble_count = 0

for keypoint, label in zip(keypoints, labels):
    if class_dict[label] == "dribble" and len(keypoint) == 544:
        dribble_count += 1
        dribble_keypoints.append(keypoint)
        dribble_labels.append(0)
    elif class_dict[label] == "ball in hand" and len(keypoint) == 544:
        ball_in_hand_count += 1
        ball_keypoints.append(keypoint)
        ball_labels.append(1)    
    elif class_dict[label] == "walk" and len(keypoint) == 544:
        walk_count += 1
        walk_keypoints.append(keypoint)
        walk_labels.append(2)
    

print(f"Dribble: {dribble_count}, Ball in hand: {ball_in_hand_count}, Walk: {walk_count}")

def random_sample(keypoints, labels, sample_size=1000):
    combined = list(zip(keypoints, labels))
    random.shuffle(combined)
    sampled = combined[:sample_size]
    keypoints_sampled, labels_sampled = zip(*sampled)
    return list(keypoints_sampled), list(labels_sampled)

walk_keypoints, walk_labels = random_sample(walk_keypoints, walk_labels)
ball_keypoints, ball_labels = random_sample(ball_keypoints, ball_labels)
dribble_keypoints, dribble_labels = random_sample(dribble_keypoints, dribble_labels)

all_keypoints = walk_keypoints + ball_keypoints + dribble_keypoints
all_labels = walk_labels + ball_labels + dribble_labels


X_train, X_test, Y_train, Y_test = train_test_split(all_keypoints, all_labels, test_size=0.2, random_state=42)
X_train, X_test, Y_train, Y_test = np.array(X_train).reshape(-1, 16, 34), np.array(X_test).reshape(-1, 16, 34), np.array(Y_train), np.array(Y_test)

# Z-score normalisation
mean = X_train.mean(axis=(0, 1))
std  = X_train.std(axis=(0, 1))  
X_train = (X_train - mean) / (std + 1e-8)
X_test  = (X_test  - mean) / (std + 1e-8)

# Saving mean and std so I can use them after training
np.save('comp6030-group-project/backend/mean-1.npy', mean)
np.save('comp6030-group-project/backend/std-1.npy', std)


model = keras.Sequential([
    layers.Input(shape=(16, 34)),                        # 16 frames, 34 features per frame
    layers.LSTM(128, return_sequences=True, dropout=0.3),# first LSTM layer
    layers.LSTM(128, dropout=0.3),                       # second LSTM layer
    layers.Dense(64, activation='relu'),                 # fully connected layer
    layers.Dropout(0.3),
    layers.Dense(3, activation='softmax')               # 3 classes, softmax
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy',]
)

model.summary()

best_model = tf.keras.callbacks.ModelCheckpoint(
    'comp6030-group-project/backend/best_neural_net_z.keras',
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=15,
    restore_best_weights=True
)

model_history = model.fit(
    X_train, Y_train,
    epochs=200,
    batch_size=32,
    validation_data=(X_test, Y_test),
    callbacks=[best_model, early_stop]
)

model = tf.keras.models.load_model('comp6030-group-project/backend/best_neural_net_z.keras')

y_pred = model.predict(X_test).argmax(axis=1)

print(f1_score(Y_test, y_pred, average='macro'))

cm = confusion_matrix(Y_test, y_pred, labels=list(range(3)))

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=simple_classes)
fig, ax = plt.subplots(figsize=(12, 12))
disp.plot(ax=ax, cmap='Blues')
ax.set_xticks(range(len(simple_classes)))
ax.set_xticklabels(simple_classes, rotation=45, ha='right')
ax.set_yticks(range(len(simple_classes)))
ax.set_yticklabels(simple_classes)
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig('comp6030-group-project/backend/confusion_matrix_z.png')

# accuracy
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(model_history.history['accuracy'], label='train')
plt.plot(model_history.history['val_accuracy'], label='val')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# loss
plt.subplot(1, 2, 2)
plt.plot(model_history.history['loss'], label='train')
plt.plot(model_history.history['val_loss'], label='val')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('comp6030-group-project/backend/loss_curves_z.png')