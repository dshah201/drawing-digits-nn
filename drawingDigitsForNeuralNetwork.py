import pip
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import pygame, sys
from PIL import Image
import numpy as np
from numpy import asarray
import cv2

pygame.init()
size = x, y = 640, 640
screen = pygame.display.set_mode(size)

clock = pygame.time.Clock()
rect = ()
screen.fill((255, 255, 255))
global screenshot, model
# label = input("What number")
# def training():
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()
# show the images
# reshpaing array to 4 dimension
# 4- dimension ( match keras API)
train_images = train_images.reshape(train_images.shape[0], 28, 28, 1)
test_images = test_images.reshape(test_images.shape[0], 28, 28, 1)
# normalize the data - shrink the data so number are between 0-1
train_images = train_images / 255.0
test_images = test_images / 255.0
# training
# create the model. sequential not linear regression  - stacking layers
model = keras.Sequential()
# adds layers
# convert 2d to 1d
model.add(keras.layers.Flatten(input_shape=(28, 28, 1)))
model.add(keras.layers.Dense(200, activation="relu"))
model.add(keras.layers.Dense(200, activation="tanh"))
model.add(keras.layers.Dense(200, activation="relu"))
model.add(keras.layers.Dense(200, activation="sigmoid"))
model.add(keras.layers.Dense(200, activation="sigmoid"))
model.add(keras.layers.Dense(200, activation="sigmoid"))
# output layer has same number of neurons as the munber of classes
# dense layer 10 nueuron,      | number of outputs  - softmax activation( for multiple classes/labels)
model.add(keras.layers.Dense(10, activation="softmax"))

# compile the model

# optimizer: TF does alot of math for you under the hood
# loss: categorical is for multiple output classes, as opposed to binary
# optimizer - tensorflow specific, loss - problem specific leave as is, metrics - what do you want in the end
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
# train model
model.fit(train_images, train_labels, epochs=8)


def testing():
    while True:
        for i in range(0, 10):
            clock.tick(60)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    sys.exit()
                cur = pygame.mouse.get_pos()
                click = pygame.mouse.get_pressed()
                if click[0] == True:  # evaluate left button
                    pygame.draw.circle(screen, (0, 0, 0), (cur[0], cur[1]), 20)

                if event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == pygame.BUTTON_RIGHT:
                        pygame.image.save(screen, "screenshot.jpg")
                        # (train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()
                        # show the images
                        # reshpaing array to 4 dimension
                        # 4- dimension ( match keras API)
                        # train_images = train_images.reshape(train_images.shape[0], 28, 28, 1)
                        # test_images = test_images.reshape(test_images.shape[0], 28, 28, 1)
                        # # normalize the data - shrink the data so number are between 0-1
                        # train_images = train_images / 255.0
                        # test_images = test_images / 255.0
                        # training
                        # create the model. sequential not linear regression  - stacking layers
                        model = keras.Sequential()
                        # adds layers
                        # convert 2d to 1d
                        model.add(keras.layers.Flatten(input_shape=(640, 640, 1)))
                        model.add(keras.layers.Dense(200, activation="relu"))
                        model.add(keras.layers.Dense(200, activation="tanh"))
                        model.add(keras.layers.Dense(200, activation="relu"))
                        model.add(keras.layers.Dense(200, activation="sigmoid"))
                        model.add(keras.layers.Dense(200, activation="sigmoid"))
                        model.add(keras.layers.Dense(200, activation="sigmoid"))
                        # output layer has same number of neurons as the munber of classes
                        # dense layer 10 nueuron,      | number of outputs  - softmax activation( for multiple classes/labels)
                        model.add(keras.layers.Dense(10, activation="softmax"))

                        # compile the model

                        # optimizer: TF does alot of math for you under the hood
                        # loss: categorical is for multiple output classes, as opposed to binary
                        # optimizer - tensorflow specific, loss - problem specific leave as is, metrics - what do you want in the end
                        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
                        # train model
                        # model.fit(train_images, test_labels, epochs=3)
                        # screenshot = Image.open("screenshot.jpg")
                        # screenshot = asarray("screenshot.jpg")
                        # print(type(screenshot))
                        # normalize the data - shrink the data so number are betwen 0-1
                        # screenshot = screenshot.reshape(screenshot.shape[0], 28, 28, 1)
                        # screenshot = screenshot / 255.0
                        img = cv2.imread('screenshot.jpg')
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        img = np.reshape(img, [1, 640, 640])
                        predictions = model.predict(img)
                        print(np.argmax(predictions[0]))
                        screen.fill((255, 255, 255))
            pygame.display.flip()


testing()
